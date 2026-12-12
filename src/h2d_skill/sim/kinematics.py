"""Kinematics and gravity of the robot from its URDF, in numpy only.

The controller's own model of the robot, as on the real one (xr_teleoperate computes the
gravity feed-forward from the URDF with Pinocchio): it does not ask the simulator. It runs
unchanged in MuJoCo and in Isaac Sim's Python, so this module imports nothing but numpy.

World frame = the URDF root link's frame (the base sits at the origin in both simulators).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])


def rpy_matrix(rpy) -> np.ndarray:
    """URDF rpy: fixed-axis roll about x, then pitch about y, then yaw about z."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * k @ k


def quat_matrix(wxyz) -> np.ndarray:
    w, x, y, z = wxyz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that turns `current` into `target`."""
    r = target @ current.T
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return v * (0.5 if angle < 1e-6 else angle / (2 * np.sin(angle)))


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4, parent frame -> joint frame at q = 0
    axis: np.ndarray
    limit: tuple[float, float] = (-np.inf, np.inf)
    effort: float = np.inf
    mimic: tuple[str, float, float] | None = None  # leader, multiplier, offset


@dataclass
class Link:
    name: str
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))


class UrdfModel:
    def __init__(self, path: str):
        root = ET.parse(path).getroot()
        self.links: dict[str, Link] = {}
        for el in root.findall("link"):
            link = Link(el.get("name"))
            inertial = el.find("inertial")
            if inertial is not None:
                link.mass = float(inertial.find("mass").get("value"))
                origin = inertial.find("origin")
                if origin is not None:
                    link.com = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
            self.links[link.name] = link
        self.joints: dict[str, Joint] = {}
        for el in root.findall("joint"):
            origin = np.eye(4)
            o = el.find("origin")
            if o is not None:
                origin[:3, :3] = rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
                origin[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            axis = el.find("axis")
            joint = Joint(el.get("name"), el.get("type"), el.find("parent").get("link"), el.find("child").get("link"),
                          origin, np.array([float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split()]))
            limit = el.find("limit")
            if limit is not None and joint.type != "continuous":
                joint.limit = (float(limit.get("lower", "-inf")), float(limit.get("upper", "inf")))
                joint.effort = float(limit.get("effort", "inf"))
            mimic = el.find("mimic")
            if mimic is not None:
                joint.mimic = (mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0)))
            self.joints[joint.name] = joint
        self.parent_joint = {j.child: j for j in self.joints.values()}
        children = {j.child for j in self.joints.values()}
        self.root = next(n for n in self.links if n not in children)
        # Joints in an order where each parent link comes before its children.
        self.order: list[Joint] = []
        frontier = [self.root]
        while frontier:
            link = frontier.pop()
            for j in self.joints.values():
                if j.parent == link:
                    self.order.append(j)
                    frontier.append(j.child)

    def positions(self, q: dict[str, float]) -> dict[str, float]:
        """Joint positions with the mimic joints filled in from their leaders (missing ones are 0)."""
        full = {}
        for j in self.joints.values():
            if j.mimic:
                leader, mult, offset = j.mimic
                full[j.name] = mult * q.get(leader, 0.0) + offset
            else:
                full[j.name] = q.get(j.name, 0.0)
        return full

    def fk(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """World pose (4x4) of every link."""
        q = self.positions(q)
        poses = {self.root: np.eye(4)}
        for j in self.order:
            t = poses[j.parent] @ j.origin
            motion = np.eye(4)
            if j.type in ("revolute", "continuous"):
                motion[:3, :3] = axis_angle(j.axis, q[j.name])
            elif j.type == "prismatic":
                motion[:3, 3] = j.axis * q[j.name]
            poses[j.child] = t @ motion
        return poses

    def chain(self, link: str) -> list[Joint]:
        """Moving joints from the root to the link."""
        joints = []
        while link in self.parent_joint:
            j = self.parent_joint[link]
            if j.type != "fixed":
                joints.append(j)
            link = j.parent
        return joints[::-1]

    def _joint_frames(self, poses, joints):
        """World origin and axis of each joint."""
        out = {}
        for j in joints:
            t = poses[j.parent] @ j.origin
            out[j.name] = (t[:3, 3], t[:3, :3] @ j.axis)
        return out

    def jacobian(self, q: dict[str, float], link: str, point: np.ndarray, joints: list[str]) -> np.ndarray:
        """6 x len(joints) Jacobian (linear; angular) of a point fixed in `link` (link frame)."""
        poses = self.fk(q)
        p = poses[link][:3, :3] @ point + poses[link][:3, 3]
        on_chain = {j.name for j in self.chain(link)}
        frames = self._joint_frames(poses, [self.joints[n] for n in joints])
        jac = np.zeros((6, len(joints)))
        for i, name in enumerate(joints):
            if name not in on_chain:
                continue
            origin, axis = frames[name]
            if self.joints[name].type == "prismatic":
                jac[:3, i] = axis
            else:
                jac[:3, i] = np.cross(axis, p - origin)
                jac[3:, i] = axis
        return jac

    def gravity(self, q: dict[str, float], joints: list[str]) -> dict[str, float]:
        """Joint torques that hold the robot still against gravity (the gravity feed-forward).

        A mimic joint's share goes to its leader (scaled by the multiplier) when the leader is
        in `joints`: the follower has no motor of its own."""
        poses = self.fk(q)
        wanted = set(joints)
        torque = dict.fromkeys(joints, 0.0)
        frames = {}
        for j in self.order:
            if j.type != "fixed":
                t = poses[j.parent] @ j.origin
                frames[j.name] = (t[:3, 3], t[:3, :3] @ j.axis, j)
        for name, link in self.links.items():
            if link.mass == 0.0:
                continue
            com = poses[name][:3, :3] @ link.com + poses[name][:3, 3]
            force = -link.mass * GRAVITY  # what the motors must push against
            for j in self.chain(name):
                origin, axis, _ = frames[j.name]
                tau = axis @ force if j.type == "prismatic" else axis @ np.cross(com - origin, force)
                if j.name in wanted:
                    torque[j.name] += tau
                elif j.mimic and j.mimic[0] in wanted:
                    torque[j.mimic[0]] += j.mimic[1] * tau
        return torque
