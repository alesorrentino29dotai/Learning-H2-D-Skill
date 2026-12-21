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
import mujoco
import numpy as np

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


def sample_spec(rng: np.random.Generator, colors: bool = False, rand: bool = False, labels: bool = False) -> dict:
    """`rand`: also the domain randomization of v7r (domain_rand.py), from a generator of its own.
    `labels` (with `colors`): the hole named by the rack's labels instead of a frame (v9); it draws
    nothing, the other fields are those of the same seed without it."""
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
    } | (_colors(rng) if colors else {}) | (_rand(rng) if rand else {}) | ({"labels": True} if labels else {})


def _rand(rng: np.random.Generator) -> dict:
    """Drawn last and from its own generator: the other fields are those of the same seed without it."""
    return {"rand": domain_rand.sample(np.random.default_rng(int(rng.integers(0, 1_000_000))))}


def _colors(rng: np.random.Generator) -> dict:
    """Drawn after the rest, so that the other fields are those of the uncoloured task."""
    order = [str(c) for c in rng.permutation(list(CAP_COLORS))]
    return {"cap": order[0], "distractors": order[1:1 + DISTRACTORS]}


def hole_name(rc) -> str:
    """(row, col) as the rack's labels name it: (1, 6) -> "B7"."""
    return f"{G.ROWS[rc[0]]}{rc[1] + 1}"


def prompt(spec: dict) -> str:
    if spec.get("labels"):
        return f"take the tube with the {spec['cap']} cap and put it into hole {hole_name(spec['hole'])}"
    if "cap" in spec:
        return f"take the tube with the {spec['cap']} cap and put it into the hole marked in {MARKER[0]}"
    (r0, c0), (r1, c1) = spec["pick"], spec["hole"]
    return (f"take the tube in row {r0 + 1}, column {c0 + 1} of the rack and put it "
            f"into the empty hole in row {r1 + 1}, column {c1 + 1}")


class Scene:
    """MuJoCo scene of one episode, its robot interface and the two policy cameras."""

    def __init__(self, spec: dict):
        self.spec = spec
        position = G.RACK["position"]
        G.RACK["position"] = tuple(spec["rack_xy"])
        cells = list(G.rack_layout(tuple(spec["pick"]), tuple(spec["hole"])))
        picks = np.random.default_rng(spec["seed"] + 11).choice(len(cells), len(spec.get("distractors", [])), replace=False)
        coloured = [cells[i] for i in picks]  # the distractors: the same tubes in the full and in the sparse rack
        try:
            # "sparse": the rack empty but for the target and the distractors (how much does the crowd weigh?)
            m, body, _, place, others = G.build_rack(tuple(spec["pick"]), tuple(spec["hole"]), spec["seed"],
                                                     marker=MARKER[1] if "cap" in spec and not spec.get("labels") else None,
                                                     only=set(coloured) if spec.get("sparse") else None,
                                                     labels=bool(spec.get("labels")))
        finally:
            G.RACK["position"] = position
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

        cam, jitter = G.RACK["camera"] | (TOP_CAMERA if "cap" in spec else {}), spec["camera"]
        m.vis.global_.fovy = cam["fovy"]
        self.renderer, self.wide = mujoco.Renderer(m, HEIGHT, WIDTH), None
        self.scene_cam, self.hand_cam = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.scene_cam.lookat[:] = np.array(cam["lookat"]) + jitter["lookat"]
        self.scene_cam.distance = cam["distance"] + jitter["distance"]
        self.scene_cam.azimuth = cam["azimuth"] + jitter["azimuth"]
        self.scene_cam.elevation = cam["elevation"] + jitter["elevation"]
        self.rack_renderer = None
        if spec.get("labels"):
            self._aim_rack_cam(position)

    def _aim_rack_cam(self, rack_xy) -> None:
        """`rack_cam` at the scene camera's eye, looking at the rack's nominal centre (RACK_VIEW)."""
        m, c = self.m, self.scene_cam
        az, el = np.radians(c.azimuth), np.radians(c.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        eye = np.array(c.lookat) - c.distance * forward
        target = np.array([rack_xy[0], rack_xy[1], G.RACK["table_z"] + RACK_VIEW["lookat_z"]])
        f = (target - eye) / np.linalg.norm(target - eye)
        x = np.cross(f, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        z = -f  # a camera looks along its -z, y up
        y = np.cross(z, x)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).flatten())
        self.rack_eye, self.rack_target = eye, target  # rack_isaac.py puts its own camera there
        cam = m.camera("rack_cam").id
        m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam] = eye, quat, RACK_VIEW["fovy"]
        mujoco.mj_forward(m, self.d)
        self.rack_renderer = mujoco.Renderer(m, RACK_VIEW["size"], RACK_VIEW["size"])

    def rack_request(self) -> dict:
        """The third image of a policy request: {} without labels."""
        rack = self.rack_view()
        return {} if rack is None else {"observation/exterior_image_2_left": rack}

    def rack_view(self) -> np.ndarray | None:
        """v9's third image, the rack close up, 224 x 224; None without labels."""
        if self.rack_renderer is None:
            return None
        self.rack_renderer.update_scene(self.d, camera="rack_cam")
        return self.rack_renderer.render().copy()

    def views(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        """Scene and wrist images, 180 x 320."""
        self.renderer.update_scene(self.d, camera=self.scene_cam)
        scene = self.renderer.render().copy()
        wrist_camera(self.hand_cam, self.kin.fk(q)[self.config["site_link"]], np.array(self.config["site_point"]))
        self.renderer.update_scene(self.d, camera=self.hand_cam)
        return scene, self.renderer.render().copy()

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


def wrist_camera(view: mujoco.MjvCamera, pose: np.ndarray, point: np.ndarray) -> None:
    """Free camera on the palm's side of the hand, toward the wrist, looking at the pinch point
    between the fingertips (a camera on the wrist, as DROID's)."""
    rot = pose[:3, :3]
    target = rot @ point + pose[:3, 3]
    eye = target + rot @ np.array([0.0, -0.07, 0.07])  # out of the palm (+z) and back toward the wrist (-y)
    forward = (target - eye) / np.linalg.norm(target - eye)
    view.lookat[:] = target
    view.distance = float(np.linalg.norm(target - eye))
    view.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    view.elevation = float(np.degrees(np.arcsin(forward[2])))
