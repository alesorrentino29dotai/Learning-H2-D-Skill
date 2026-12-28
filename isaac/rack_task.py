"""The rack task as a policy sees it, shared by the demonstration recorder
(record_pinch_demos.py) and the policy client (pi05_mujoco.py), so that both build the same
scene, see the same images and speak the same actions.

An episode is a `spec` (a dict): the tube to take and the hole to put it in, the liquid
volumes' seed, where the rack stands, the contact parameters and a small offset of the scene
camera. `sample_spec` draws one; the physical parameters are drawn within the ranges where
the scripted pinch was found to hold (isaac/README.md, sensitivity).

The policy's view, in DROID's terms (openpi's `pi05_droid`):
- `exterior_image_1_left`: the scene camera, `wrist_image_left`: a camera following the
  right hand, both 320 x 180 (DROID's resolution; openpi pads them to 224 x 224);
- v9 (`labels`): `exterior_image_2_left`, the rack seen close up, 224 x 224 (Scene.rack_view):
  the printed labels are unreadable in the scene camera's 320 x 180 (a label 1 to 2 pixels);
- v12 (`visual` / `robot`, with_robot_cameras): the robot's own cameras instead, the head's and
  the right wrist's (HEAD_CAMERA, WRIST_CAMERA), under the same two names; no third image;
- v13 (v12 with `overlay`): v10's ring on those two images, the wrist's moving with the hand
  (robot_marks): the hole is the software's to choose, and no camera of the robot reads the labels;
- v10 (`overlay`, with `labels`): a ring drawn by software round the hole in the scene image and
  in the rack's close-up (hole_marker.py), where a vision module that knows the rack's pose would
  put it; the prompt says "the hole circled in cyan" and names no row or column;
- `joint_position`: the 7 joints of the H2-D's right arm, `gripper_position`: the closure of
  the thumb-index pinch, 0 open .. 1 closed;
- actions: 7 joint velocities (rad/s) + gripper position, at 15 Hz. A velocity moves the
  arm's position target by velocity / 15 per frame; the gripper position sets the pinch
  posture (open .. closed). Motors as grasp_control: same gains, gravity compensated.
"""

from __future__ import annotations

from collections import deque

import domain_rand
import grasp_mujoco as G
import hole_marker
import mujoco
import numpy as np
import visual_rand

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M
from h2d_skill.sim.grasp_control import MotorCmd
from h2d_skill.sim.kinematics import UrdfModel
from h2d_skill.sim.lowcmd_mujoco import MujocoRobot

POLICY_HZ = 15
TICKS = round(C.FPS / POLICY_HZ)  # control periods (30 Hz) per policy frame
WIDTH, HEIGHT = 320, 180
MAX_TIME = 40.0  # s
# Ranges of the physical parameters (sensitivity runs: the pinch held over all of them)
TORSION = (0.001, 0.02)  # m, MuJoCo torsional friction of fingertip / cap
FRICTION = (0.5, 1.5)  # fingertip / cap
HAND_KP = (4.0, 12.0)
RACK_JITTER = 0.01  # m, rack position
CAMERA_JITTER = {"lookat": 0.01, "azimuth": 3.0, "elevation": 2.0, "distance": 0.02}
# Coloured target (v5): the prompt names what the cameras see. The tube to take wears a cap of
# one colour, DISTRACTORS other tubes the other colours (so the colour must be read), the hole
# is marked by a frame; the scene camera looks down more steeply, or the tubes in front hide
# the frame. Without `colors` in sample_spec, the row / column task of v1-v4, unchanged.
CAP_COLORS = {"red": (0.85, 0.08, 0.08, 1.0), "blue": (0.10, 0.30, 0.95, 1.0),
              "white": (0.97, 0.97, 0.97, 1.0), "black": (0.05, 0.05, 0.05, 1.0)}
DISTRACTORS = 2
MARKER = ("orange", (1.0, 0.50, 0.0, 1.0))
TOP_CAMERA = {"elevation": -55.0, "distance": 0.5}
# v9: the hole is named by the rack's printed labels ("hole B7", grasp_mujoco.add_rack_labels), no
# frame on it. The labels are 1 to 2 pixels in the scene camera, so a third image shows the rack
# close up: a camera at the scene camera's place (the same jitter), aimed at where the rack's
# tray stands (not at the rack's own, jittered place) with a narrower field of view, as a fixed
# crop of a higher resolution camera on the bench would. Nothing tells it where the hole is.
RACK_VIEW = {"size": 224, "fovy": 34.0, "lookat_z": 0.02}  # lookat: the rack's nominal centre, 2 cm up
# v10: the hole marked by a ring that software draws on the two fixed cameras' images (hole_marker.py),
# not by its printed name. The ring's place is the hole's in the rack's pose as a vision module
# would estimate it once, before the robot moves: off by OVERLAY's errors (estimates of a fiducial
# or a fitted rack model at half a metre, not measured), the same for the whole episode. The labels
# stay printed, as on the tray, but nothing names them.
OVERLAY = {"shift": 0.002, "yaw": 1.0}  # standard deviations: m along x and along y, degrees about the rack's centre
# v13: the ring on the robot's own cameras' images (v12's). The rack's pose is estimated from the head
# camera's image (OVERLAY's errors) and the ring drawn back into it; into the wrist camera's it goes
# through the arm's joint angles and that camera's place on the wrist as calibrated, both a little
# wrong: OVERLAY_WRIST, that camera's pose as the software has it against the true one, the same for
# the whole episode. Not measured, and less an estimate than what the vision module must keep to: a
# ring half a pitch (9 mm) off names another hole, and nothing else in the images names the right
# one. With these the wrist's ring is 3 mm off per axis at 30 cm (OVERLAY's 2 mm included), over 9 mm
# in 1 episode of 100; joint angles and a calibration of 1 degree alone would be 6 mm off per axis:
# the module has to find the rack in the wrist camera's image too
OVERLAY_WRIST = {"shift": 0.0015, "turn": 0.3}  # standard deviations: m along each of the camera's axes, degrees about each
# v12: the robot's own cameras instead of cameras on the bench. The H2-D has a stereo camera in its
# head and one camera on each wrist, no other: v9's scene camera and rack close-up would be two more
# cameras to put on every bench. With a spec's "visual" / "robot" (with_robot_cameras) the policy's
# two images are the head's and the right wrist's, and there is no third.
# HEAD_CAMERA: the head's left camera as Unitree's calibration of one H2-D has it (unitree_sim_isaaclab,
# calib/uniclib_calibration_h2_d.json, of 1 Dec 2026): "pose" on head_yaw_link, the columns OpenCV's
# optical axes (x right, y down, z forward) and the eye, and its field of view, 129.5 x 114.9
# degrees (fx 128.4, fy 143.0 at 544 x 448, not square pixels: here 608 x 448 square ones). The neck
# looks down (visual_rand.HEAD_PITCH): level, the rack is below the image. The policy gets "crop"
# (left, top, right, bottom: 272 x 224), the bench and both hands, a quarter of the image: whole and
# shrunk to pi0.5's 224 pixels the rack would be 30 pixels long. The head's shell is not drawn: the
# camera looks out of a window the URDF's mesh does not have.
HEAD_CAMERA = {"link": "head_yaw_link", "hidden": ("head_yaw_link", "head_pitch_link"),
               "pose": [[-0.025114685873490195, 0.004797224411065726, 0.9996730661528428, 0.08584709988813288],
                        [-0.999684575473494, -0.0001665094668317213, -0.025114175976481468, 0.030613529666544438],
                        [4.5976691192939345e-05, -0.9999884793899114, 0.0047998930817817476, 0.01100009714037178]],
               "joints": ("head_pitch_joint", "head_yaw_joint"), "fovy": 114.9, "size": (448, 608), "crop": (168, 224, 440, 448)}
# WRIST_CAMERA: the right wrist's, on right_wrist_yaw_link (x along the hand, y out of the palm, z
# toward the thumb). The calibration's pose is another hand's bracket: with a Dex5 it falls on the
# little finger's base. The H2-D is not here yet, so the place is chosen and the bracket will be made
# to it: 10 cm to the little finger's side of the wrist, looking at the pinch point ("target"), the
# image's top toward "up" (the world's, as the hand works). Of 6 places tried on v11's episodes (27
# Dec 2026, two episodes) it sees the cap in 83-89 % of the approach's frames and the hole in all of
# the carry's, the whole rack with them, and stays 8.5 cm from rack and tubes; v9's wrist camera, 10
# cm under the palm, came within 1-2 cm of the tubes, where no camera fits. Field of view: the
# calibration's (fx 302 at 640 x 480), stored at half that size.
WRIST_CAMERA = {"link": "right_wrist_yaw_link", "eye": (0.10, 0.0, -0.10), "target": (0.167, 0.047, 0.023),
                "up": (-0.5, -0.82, -0.25), "fovy": 77.0, "size": (240, 320)}
# the robot's whole upper body and the rack, from its front right: for the videos, no policy sees it
OVERVIEW = {"lookat": [0.25, -0.05, 1.10], "distance": 1.45, "azimuth": 150.0, "elevation": -15.0, "size": (480, 640)}

# Touch for the policy (v5): the normal contact force on each part of the right hand (palm and
# the five fingers) from anything that is not the hand, as a contact flag and a force on a fixed
# scale, both in 0 .. 1. A fixed scale, not openpi's quantiles: the forces are 0 most of the time
# and quantiles would squash them. Not the modelled Dex5 pressure sensors (dex5.Tactile): their
# sites do not cover the very tips, and in the pinch from above they read 0 throughout while
# thumb and index press the cap with ~5.6 N. An ideal force sensor per finger, then.
TOUCH_PARTS = ("palm", *dex5.FINGERS)
TOUCH_SCALE_N = 10.0  # N; the pinch holds the cap with ~6 N


def valid_pair(pick, hole) -> bool:
    """The two free patches do not overlap and the tube moves at least 3 columns."""
    free = {(hole[0] + dr, hole[1] + dc) for dc, dr in ((0, 0), *dex5.PINCH_FREE)}
    return abs(pick[1] - hole[1]) >= 3 and tuple(pick) not in free


def sample_spec(rng: np.random.Generator, colors: bool = False, rand: bool = False, labels: bool = False,
                overlay: bool = False, visual: bool = False, rigid: bool = False) -> dict:
    """`rand`: also the domain randomization of v7r (domain_rand.py), from a generator of its own.
    `labels` (with `colors`): the hole named by the rack's labels instead of a frame (v9); it draws
    nothing, the other fields are those of the same seed without it. `overlay` (with `labels`): the
    hole marked by the software's ring instead of named (v10); it draws nothing either. `visual`
    (v11): the cameras' poses, the table's height and the scene's look (visual_rand.py), drawn after
    all the rest from a generator of its own. `rigid` (v11): stiff tube / rack contacts, drawn in
    domain_rand's stiff range with `rand`, domain_rand.RACK_RIGID without; it draws nothing."""
    while True:
        pick = (int(rng.integers(0, 5)), int(rng.integers(0, 10)))
        hole = (int(rng.integers(0, 5)), int(rng.integers(0, 10)))
        if valid_pair(pick, hole):
            break
    x, y = G.RACK["position"]
    return {
        "pick": pick, "hole": hole, "seed": int(rng.integers(0, 1_000_000)),
        "rack_xy": [round(x + rng.uniform(-RACK_JITTER, RACK_JITTER), 4), round(y + rng.uniform(-RACK_JITTER, RACK_JITTER), 4)],
        "torsion": round(float(np.exp(rng.uniform(*np.log(TORSION)))), 4),
        "friction": round(float(rng.uniform(*FRICTION)), 3),
        "hand_kp": round(float(rng.uniform(*HAND_KP)), 2),
        "camera": {k: round(float(rng.uniform(-v, v)), 4) for k, v in CAMERA_JITTER.items()},
    } | (_colors(rng) if colors else {}) | (_rand(rng, rigid) if rand else {}) | ({"labels": True} if labels else {}) | (
        {"overlay": True} if overlay else {}) | ({"rigid": True} if rigid else {}) | (
        {"visual": visual_rand.sample(np.random.default_rng(int(rng.integers(0, 1_000_000))))} if visual else {})


def _rand(rng: np.random.Generator, rigid: bool = False) -> dict:
    """Drawn last and from its own generator: the other fields are those of the same seed without it."""
    return {"rand": domain_rand.sample(np.random.default_rng(int(rng.integers(0, 1_000_000))), rigid=rigid)}


def _colors(rng: np.random.Generator) -> dict:
    """Drawn after the rest, so that the other fields are those of the uncoloured task."""
    order = [str(c) for c in rng.permutation(list(CAP_COLORS))]
    return {"cap": order[0], "distractors": order[1:1 + DISTRACTORS]}


def hole_name(rc) -> str:
    """(row, col) as the rack's labels name it: (1, 6) -> "B7"."""
    return f"{G.ROWS[rc[0]]}{rc[1] + 1}"


def prompt(spec: dict) -> str:
    if spec.get("overlay"):
        return f"take the tube with the {spec['cap']} cap and put it into the hole circled in {hole_marker.NAME}"
    if spec.get("labels"):
        return f"take the tube with the {spec['cap']} cap and put it into hole {hole_name(spec['hole'])}"
    if "cap" in spec:
        return f"take the tube with the {spec['cap']} cap and put it into the hole marked in {MARKER[0]}"
    (r0, c0), (r1, c1) = spec["pick"], spec["hole"]
    return (f"take the tube in row {r0 + 1}, column {c0 + 1} of the rack and put it "
            f"into the empty hole in row {r1 + 1}, column {c1 + 1}")


def scene_camera(spec: dict) -> dict:
    """The scene camera of an episode as a MuJoCo free camera's lookat, distance, azimuth and
    elevation, and its field of view: G.RACK's (steeper with colours), moved by the spec's jitter
    and, with "visual", by visual_rand's wider one."""
    cam, jitter = G.RACK["camera"] | (TOP_CAMERA if "cap" in spec else {}), spec["camera"]
    wide = spec.get("visual", {}).get("camera", {})
    return {"lookat": np.array(cam["lookat"]) + jitter["lookat"] + np.array(wide.get("lookat", 0.0)),
            "fovy": cam["fovy"] + wide.get("fovy", 0.0),
            **{k: cam[k] + jitter[k] + wide.get(k, 0.0) for k in ("distance", "azimuth", "elevation")}}


def _eye(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    az, el = np.radians(cam["azimuth"]), np.radians(cam["elevation"])
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return cam["lookat"] - cam["distance"] * forward, forward


def rack_target(spec: dict) -> np.ndarray:
    """What the rack's close-up looks at: the rack's nominal centre (not its own, jittered place),
    on the nominal table; with "visual", on the episode's table."""
    return np.array([*G.RACK["position"], (table_z(spec) if "visual" in spec else G.RACK["table_z"]) + RACK_VIEW["lookat_z"]])


def cameras(spec: dict) -> dict:
    """The two fixed cameras of an episode, as hole_marker.project takes them. "scene":
    scene_camera. "rack" (v9): at the scene camera's eye, looking at rack_target with RACK_VIEW's
    field of view. With "visual" the camera stands anywhere within visual_rand's range, and the
    close-up is a crop someone framed on that bench: its field of view is narrowed or widened
    with the camera's distance, so that it shows as much bench as from the nominal place."""
    eye, forward = _eye(scene_camera(spec))
    target, fovy = rack_target(spec), RACK_VIEW["fovy"]
    if "visual" in spec:
        nominal = _eye(scene_camera({k: v for k, v in spec.items() if k != "visual"} | {"camera": dict.fromkeys(CAMERA_JITTER, 0.0)}))[0]
        ratio = np.linalg.norm(rack_target({}) - nominal) / np.linalg.norm(target - eye)
        fovy = float(np.degrees(2 * np.arctan(np.tan(np.radians(fovy) / 2) * ratio)))
    return {"scene": {"eye": eye, "forward": forward, "fovy": scene_camera(spec)["fovy"], "width": WIDTH, "height": HEIGHT},
            "rack": {"eye": eye, "forward": (target - eye) / np.linalg.norm(target - eye), "fovy": fovy,
                     "width": RACK_VIEW["size"], "height": RACK_VIEW["size"]}}


def with_robot_cameras(spec: dict) -> dict:
    """The episode as the robot's own cameras see it (v12): visual_rand.robot_cameras of its seed
    under its "visual". Nothing else of the spec changes: the physics is that of the same episode."""
    return spec | {"visual": spec.get("visual", {}) | {"robot": visual_rand.robot_cameras(spec["seed"])}}


def _rotation(degrees) -> np.ndarray:
    """Turns about x, then y, then z."""
    out = np.eye(3)
    for axis, angle in enumerate(np.radians(degrees)):
        c, s, turn = np.cos(angle), np.sin(angle), np.eye(3)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        turn[i, i], turn[i, j], turn[j, i], turn[j, j] = c, -s, s, c
        out = turn @ out
    return out


def wrist_camera_pose(robot: dict) -> np.ndarray:
    """WRIST_CAMERA on its link in an episode, 3 x 4 as HEAD_CAMERA's "pose": looking from "eye" at
    "target", then moved by the episode's "wrist_shift" and turned about its own axes by "wrist_turn"."""
    eye, target = np.array(WRIST_CAMERA["eye"]), np.array(WRIST_CAMERA["target"])
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, WRIST_CAMERA["up"])
    x /= np.linalg.norm(x)
    axes = np.column_stack([x, np.cross(z, x), z]) @ _rotation(robot["wrist_turn"])
    return np.column_stack([axes, eye + robot["wrist_shift"]])


def robot_mounts(m: mujoco.MjModel, spec: dict) -> dict:
    """The robot's own cameras of an episode (v12), {} without them: per camera the body it rides
    and its pose there (3 x 4: OpenCV's axes and the eye). The head's is given on the body the neck
    stands on, with the episode's neck angles in it: the recorded states and the motors hold the
    neck straight, and only this camera would see it move."""
    robot = spec.get("visual", {}).get("robot")
    if robot is None:
        return {}
    d = mujoco.MjData(m)
    for joint, angle in zip(HEAD_CAMERA["joints"], (robot["head_pitch"], robot["head_yaw"])):
        d.qpos[m.joint(joint).qposadr[0]] = angle
    mujoco.mj_kinematics(m, d)
    head, base = m.body(HEAD_CAMERA["link"]).id, m.body(m.joint(HEAD_CAMERA["joints"][0]).bodyid[0]).parentid[0]
    pose = np.array(HEAD_CAMERA["pose"])
    axes = d.xmat[base].reshape(3, 3).T @ d.xmat[head].reshape(3, 3) @ pose[:, :3]
    eye = d.xmat[base].reshape(3, 3).T @ (d.xmat[head].reshape(3, 3) @ pose[:, 3] + d.xpos[head] - d.xpos[base])
    return {"head": {"body": int(base), "pose": np.column_stack([axes, eye])},
            "wrist": {"body": int(m.body(WRIST_CAMERA["link"]).id), "pose": wrist_camera_pose(robot)}}


def camera_world(d: mujoco.MjData, mount: dict) -> tuple[np.ndarray, np.ndarray]:
    """A mounted camera's eye and axes (OpenCV's, as columns) in the world, in the state `d` is in
    (its body poses: after mj_kinematics)."""
    rot, pose = d.xmat[mount["body"]].reshape(3, 3), mount["pose"]
    return rot @ pose[:, 3] + d.xpos[mount["body"]], rot @ pose[:, :3]


def table_z(spec: dict) -> float:
    """The table top's height in an episode: G.RACK's, moved by visual_rand's "table_dz"."""
    return G.RACK["table_z"] + spec.get("visual", {}).get("table_dz", 0.0)


def estimated_hole(spec: dict, error: bool = True) -> np.ndarray:
    """The centre of the hole's rim in the world, in the rack's pose as a vision module estimates it
    once, before the robot moves (OVERLAY; `error` False: in its true pose). From the spec alone."""
    centers = L.RACK_D13.hole_centers()
    hole = centers[spec["hole"][0] * L.RACK_D13.cols + spec["hole"][1]]
    rng = np.random.default_rng(spec["seed"] + 211)
    shift, yaw = rng.normal(0.0, OVERLAY["shift"], 2), np.radians(rng.normal(0.0, OVERLAY["yaw"]))
    if not error:
        shift, yaw = np.zeros(2), 0.0
    turned = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ hole
    return np.array([*(np.array(spec["rack_xy"]) + shift + turned), table_z(spec) + L.RACK_D13.size[2]])


def overlay_pixels(spec: dict, error: bool = True) -> dict:
    """Where v10's ring goes in the "scene" and in the "rack" image: estimated_hole, seen by each
    camera. From the spec alone, no simulation: the same for the recorder, the client and the
    training samples."""
    point = estimated_hole(spec, error)
    return {view: hole_marker.project(point, **cam) for view, cam in cameras(spec).items()}


def robot_marks(spec: dict, d: mujoco.MjData, mounts: dict, error: bool = True) -> dict:
    """Where v13's ring goes in the robot's own cameras' images in the state `d` is in (its body
    poses): {"head", "wrist"}, each (u, v, radius) in the image the policy gets, or None where the
    hole is out of it. The head's: estimated_hole seen by the head camera, in its crop. The wrist's:
    seen by the wrist camera where the software has it (OVERLAY_WRIST). `error` False: the true hole
    in the true cameras."""
    point = estimated_hole(spec, error)
    rng = np.random.default_rng(spec["seed"] + 223)
    shift, turn = rng.normal(0.0, OVERLAY_WRIST["shift"], 3), rng.normal(0.0, OVERLAY_WRIST["turn"], 3)
    (head_h, head_w), (wrist_h, wrist_w) = HEAD_CAMERA["size"], WRIST_CAMERA["size"]
    left, top, right, bottom = HEAD_CAMERA["crop"]
    head = hole_marker.project_pose(point, *camera_world(d, mounts["head"]), HEAD_CAMERA["fovy"], head_w, head_h)
    if head is not None:
        u, v, radius = head[0] - left, head[1] - top, head[2]
        head = (round(u, 2), round(v, 2), radius) if -radius < u < right - left + radius and -radius < v < bottom - top + radius else None
    eye, axes = camera_world(d, mounts["wrist"])
    if error:
        eye, axes = eye + axes @ shift, axes @ _rotation(turn)
    return {"head": head, "wrist": hole_marker.project_pose(point, eye, axes, WRIST_CAMERA["fovy"], wrist_w, wrist_h)}


class Scene:
    """MuJoCo scene of one episode, its robot interface and the two policy cameras."""

    def __init__(self, spec: dict):
        self.spec = spec
        position, table = G.RACK["position"], G.RACK["table_z"]
        G.RACK["position"], G.RACK["table_z"] = tuple(spec["rack_xy"]), table_z(spec)
        cells = list(G.rack_layout(tuple(spec["pick"]), tuple(spec["hole"])))
        picks = np.random.default_rng(spec["seed"] + 11).choice(len(cells), len(spec.get("distractors", [])), replace=False)
        coloured = [cells[i] for i in picks]  # the distractors: the same tubes in the full and in the sparse rack
        try:
            # "sparse": the rack empty but for the target and the distractors (how much does the crowd weigh?)
            m, body, _, place, others = G.build_rack(tuple(spec["pick"]), tuple(spec["hole"]), spec["seed"],
                                                     marker=MARKER[1] if "cap" in spec and not spec.get("labels") else None,
                                                     only=set(coloured) if spec.get("sparse") else None,
                                                     labels=bool(spec.get("labels")),
                                                     round_bottom=bool(spec.get("round")))
        finally:
            G.RACK["position"], G.RACK["table_z"] = position, table
        if "cap" in spec:
            m.geom_rgba[m.geom("tube_target_cap").id] = CAP_COLORS[spec["cap"]]
            for (r, c), color in zip(coloured, spec["distractors"]):
                m.geom_rgba[m.geom(f"tube_{r}_{c}_cap").id] = CAP_COLORS[color]
        for g in range(m.ngeom):  # fingertip / cap contact: MuJoCo takes the larger of the pair, both are set
            if ("_hand_" in m.body(m.geom_bodyid[g]).name and m.geom_conaffinity[g]) or m.geom(g).name == "tube_target_cap":
                m.geom_friction[g] = (spec["friction"], spec["torsion"], 1e-4)
        self.config = M.lowcmd_config("right", "pinch")
        if "rand" in spec:
            domain_rand.apply(m, spec["rand"], body, self.config["arm"])
        elif spec.get("rigid"):
            domain_rand.rigid(m, body)
        if "visual" in spec:
            # the tabletop scene's green disc (where its can goes) lies by the rack, 2 mm thick, and where
            # the rack stands nearer it covers the labels D and E: no bench has it, v11 does not show it
            m.geom_rgba[m.geom("target").id, 3] = 0.0
        self.m, self.d, self.body, self.place = m, mujoco.MjData(m), body, place
        can = m.joint("can_free").qposadr[0]
        self.d.qpos[can:can + 3] = (3.0, 3.0, 0.5)  # the tabletop scene's can: out of the way
        mujoco.mj_forward(m, self.d)
        self.config["hand_gains"] = [spec["hand_kp"], 0.3]
        self.robot = MujocoRobot(m, self.d, self.config, body, tuple(others))
        self.kin = UrdfModel(str(G.URDF))
        self.substeps = round(1.0 / (C.FPS * M.TIMESTEP))
        self.obj_q = m.joint(f"{body}_free").qposadr[0]
        self.start_z = float(self.d.qpos[self.obj_q + 2])
        self.top_z = self.start_z
        # domain_rand's latency: a command reaches the motors that many control periods late
        self.pending = deque(maxlen=spec["rand"]["latency"] + 1) if "rand" in spec else None

        cam = scene_camera(spec)
        m.vis.global_.fovy = cam["fovy"]
        self.renderer, self.wide = mujoco.Renderer(m, HEIGHT, WIDTH), None
        self.scene_cam, self.hand_cam = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.scene_cam.lookat[:] = cam["lookat"]
        self.scene_cam.distance, self.scene_cam.azimuth, self.scene_cam.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
        self.wrist_shift = np.array(spec.get("visual", {}).get("wrist", (0.0, 0.0, 0.0)))  # of the wrist camera's eye, in the hand
        self.rack_renderer = None
        self.mounts = robot_mounts(m, spec)  # v12: the robot's own cameras; {}: the bench's
        if self.mounts:
            self._mount_robot_cameras()
        elif spec.get("labels"):
            self._aim_rack_cam()
        # v10: the ring's pixel in "scene" and "rack"; v13, the robot's own cameras: in marks(), the wrist's moves
        self.overlay = overlay_pixels(spec) if spec.get("overlay") and not self.mounts else None

    def _mount_robot_cameras(self) -> None:
        """The model's "head" and "wrist_right" cameras where robot_mounts has the robot's own, with
        their fields of view; the head's shell hidden (HEAD_CAMERA)."""
        m = self.m
        for name, key, camera in (("head", "head", HEAD_CAMERA), ("wrist_right", "wrist", WRIST_CAMERA)):
            mount, cam, quat = self.mounts[key], m.camera(name).id, np.zeros(4)
            # a MuJoCo camera looks along its -z, y up: OpenCV's axes with y and z turned over
            mujoco.mju_mat2Quat(quat, (mount["pose"][:, :3] @ np.diag([1.0, -1.0, -1.0])).flatten())
            m.cam_bodyid[cam], m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam] = mount["body"], mount["pose"][:, 3], quat, camera["fovy"]
        hidden = [m.body(name).id for name in HEAD_CAMERA["hidden"]]
        m.geom_rgba[np.isin(m.geom_bodyid, hidden), 3] = 0.0
        mujoco.mj_forward(m, self.d)
        self.head_renderer = mujoco.Renderer(m, *HEAD_CAMERA["size"])
        self.wrist_renderer = mujoco.Renderer(m, *WRIST_CAMERA["size"])

    def _aim_rack_cam(self) -> None:
        """`rack_cam` at the scene camera's eye, looking at the rack's nominal centre (cameras)."""
        m, rack = self.m, cameras(self.spec)["rack"]
        eye, f = rack["eye"], rack["forward"]
        target = rack_target(self.spec)
        x = np.cross(f, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        z = -f  # a camera looks along its -z, y up
        y = np.cross(z, x)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).flatten())
        self.rack_eye, self.rack_target, self.rack_fovy = eye, target, rack["fovy"]  # rack_isaac.py puts its own camera there
        cam = m.camera("rack_cam").id
        m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam] = eye, quat, rack["fovy"]
        mujoco.mj_forward(m, self.d)
        self.rack_renderer = mujoco.Renderer(m, RACK_VIEW["size"], RACK_VIEW["size"])

    def rack_request(self) -> dict:
        """The third image of a policy request: {} without labels."""
        rack = self.rack_view()
        return {} if rack is None else {"observation/exterior_image_2_left": rack}

    def rack_view(self) -> np.ndarray | None:
        """v9's third image, the rack close up, 224 x 224 (v10: with the ring); None without labels."""
        if self.rack_renderer is None:
            return None
        self.rack_renderer.update_scene(self.d, camera="rack_cam")
        rack = self.rack_renderer.render().copy()
        return rack if self.overlay is None else hole_marker.draw(rack, self.overlay["rack"], "rack")

    def marked(self, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The policy's two images with the software's ring, in the state the scene is in; as they
        are without "overlay". v10: on the scene's (the rack's close-up has its own in rack_view);
        v13, the robot's own cameras: on the head's and on the wrist's (robot_marks)."""
        if not self.spec.get("overlay"):
            return first, second
        if not self.mounts:
            return hole_marker.draw(first, self.overlay["scene"], "scene"), second
        marks = robot_marks(self.spec, self.d, self.mounts)
        return tuple(image if marks[view] is None else hole_marker.draw(image, marks[view][:2], view, marks[view][2])
                     for image, view in ((first, "head"), (second, "wrist")))

    def views(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        """Scene and wrist images, 180 x 320 (v10: the scene's with the ring). v12, the robot's own
        cameras: the head's crop, 224 x 272, and the wrist's image, 240 x 320 (v13: both with the ring)."""
        if self.mounts:
            mujoco.mj_camlight(self.m, self.d)  # the cameras' poses of the bodies' present ones
            left, top, right, bottom = HEAD_CAMERA["crop"]
            self.head_renderer.update_scene(self.d, camera="head")
            head = self.head_renderer.render()[top:bottom, left:right].copy()
            self.wrist_renderer.update_scene(self.d, camera="wrist_right")
            return self.marked(head, self.wrist_renderer.render().copy())
        self.renderer.update_scene(self.d, camera=self.scene_cam)
        scene = self.renderer.render().copy()
        wrist_camera(self.hand_cam, self.kin.fk(q)[self.config["site_link"]], np.array(self.config["site_point"]), self.wrist_shift)
        self.renderer.update_scene(self.d, camera=self.hand_cam)
        return self.marked(scene, self.renderer.render().copy())

    def overview(self) -> np.ndarray:
        """The robot's whole upper body and the rack (OVERVIEW), 480 x 640."""
        if self.wide is None:
            self.wide, self.wide_cam = mujoco.Renderer(self.m, *OVERVIEW["size"]), mujoco.MjvCamera()
            self.wide_cam.lookat[:] = OVERVIEW["lookat"]
            self.wide_cam.distance, self.wide_cam.azimuth, self.wide_cam.elevation = (
                OVERVIEW[k] for k in ("distance", "azimuth", "elevation"))
        self.wide.update_scene(self.d, camera=self.wide_cam)
        return self.wide.render().copy()

    def touch(self) -> np.ndarray:
        """12 values: contact flag (over 10 g, the Dex5 sensor's threshold) of palm, thumb .. little, then
        their force / TOUCH_SCALE_N, capped at 1."""
        m, d, part = self.m, self.d, self.robot.finger  # hand body -> 0 palm, 1 thumb .. 5 little
        f, wrench = np.zeros(len(TOUCH_PARTS)), np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in part) != (b2 in part):
                mujoco.mj_contactForce(m, d, i, wrench)
                f[part[b1 if b1 in part else b2]] += abs(float(wrench[0]))
        return np.concatenate([(f > dex5.TAXEL_RANGE_N[0]).astype(np.float32), np.minimum(f / TOUCH_SCALE_N, 1.0)]).astype(np.float32)

    def state(self, q: dict, closure: float) -> tuple[np.ndarray, np.ndarray]:
        return np.array([q[n] for n in self.config["arm"]], np.float32), np.array([closure], np.float32)

    def step(self, cmd: dict) -> None:
        if self.pending is not None:
            self.pending.append(cmd)
            cmd = self.pending[0]
        self.robot.apply(cmd)
        self.robot.step(self.substeps)
        self.top_z = max(self.top_z, float(self.d.qpos[self.obj_q + 2]))

    def result(self) -> dict:
        d, m = self.d, self.m
        bottom = d.qpos[self.obj_q:self.obj_q + 3]
        axis = d.xmat[m.body(self.body).id].reshape(3, 3)[:, 2]
        hole, base_z, diameter = np.array(self.place["hole"]), self.place["base_z"], self.place["tube_diameter"]
        seated = L.seated(bottom, axis, hole, base_z, diameter)
        # where the tube ended: from the marked hole (x y, the rack's axes are the world's), above the
        # rack's base, and the cell it stands in if it is seated in a hole, the marked one or another
        spec = L.RACK_D13
        centers = spec.hole_centers() + hole - spec.hole_centers()[self.spec["hole"][0] * spec.cols + self.spec["hole"][1]]
        cell = int(np.argmin(np.linalg.norm(centers - bottom[:2], axis=1)))
        in_cell = L.seated(bottom, axis, centers[cell], base_z, diameter)["in_hole"]
        return {"time_s": round(float(d.time), 2), "max_lift_m": round(self.top_z - self.start_z, 3),
                "picked": self.top_z - self.start_z > 0.02,
                "hole_error_mm": round(1000 * float(np.linalg.norm(bottom[:2] - hole)), 2),
                "hole_offset_mm": [round(1000 * float(v), 2) for v in bottom[:2] - hole],
                "bottom_above_base_mm": round(1000 * float(bottom[2] - base_z), 2),
                "seated_cell": list(divmod(cell, spec.cols)) if in_cell else None,
                **seated, "touched_others": {k: round(v, 2) for k, v in self.robot.collisions.items()}}

    def close(self) -> None:
        self.renderer.close()
        if self.rack_renderer is not None:
            self.rack_renderer.close()
        if self.wide is not None:
            self.wide.close()
        if self.mounts:
            self.head_renderer.close()
            self.wrist_renderer.close()


class DroidMotors:
    """Joint velocity + gripper position actions to motor commands, as described above.
    `positions`: the actions are absolute joint targets instead (openpi's recommended joint
    position actions; the server turns its delta actions back into absolute ones)."""

    def __init__(self, scene: Scene, q: dict, positions: bool = False):
        self.positions = positions
        cfg, kin = scene.config, scene.kin
        self.cfg, self.kin = cfg, kin
        self.arm, self.other, self.hand = cfg["arm"], cfg["other_arm"], cfg["hand_driven"]
        self.lo = np.array([kin.joints[n].limit[0] for n in self.arm])
        self.hi = np.array([kin.joints[n].limit[1] for n in self.arm])
        self.target = np.array([q[n] for n in self.arm])
        self.q_hold = {n: q[n] for n in self.other}
        self.closure = 0.0

    def act(self, action: np.ndarray) -> None:
        arm = np.asarray(action[:7])
        self.target = np.clip(arm if self.positions else self.target + arm / POLICY_HZ, self.lo, self.hi)
        self.closure = float(np.clip(action[7], 0.0, 1.0))

    def commands(self, q: dict) -> dict[str, MotorCmd]:
        cfg = self.cfg
        gravity = self.kin.gravity(q, self.arm + self.other + self.hand)
        cmd = {}
        for n, v in zip(self.arm, self.target):
            kp, kd = cfg["arm_gains"][n]
            cmd[n] = MotorCmd(float(v), kp=kp, kd=kd, tau=gravity[n])
        for n in self.other:
            kp, kd = cfg["arm_gains"][n]
            cmd[n] = MotorCmd(self.q_hold[n], kp=kp, kd=kd, tau=gravity[n])
        kp, kd = cfg["hand_gains"]
        for n in self.hand:
            cmd[n] = MotorCmd(cfg["open"][n] + self.closure * (cfg["closed"][n] - cfg["open"][n]), kp=kp, kd=kd, tau=gravity[n])
        return cmd


def wrist_camera(view: mujoco.MjvCamera, pose: np.ndarray, point: np.ndarray, shift=(0.0, 0.0, 0.0)) -> None:
    """Free camera on the palm's side of the hand, toward the wrist, looking at the pinch point
    between the fingertips (a camera on the wrist, as DROID's). `shift`: of its eye, in the hand's
    axes (visual_rand's "wrist": where the bracket really holds it)."""
    rot = pose[:3, :3]
    target = rot @ point + pose[:3, 3]
    eye = target + rot @ (np.array([0.0, -0.07, 0.07]) + shift)  # out of the palm (+z) and back toward the wrist (-y)
    forward = (target - eye) / np.linalg.norm(target - eye)
    view.lookat[:] = target
    view.distance = float(np.linalg.norm(target - eye))
    view.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    view.elevation = float(np.degrees(np.arcsin(forward[2])))
