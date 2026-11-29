"""Simulated sensors of the H2-D Flagship and the ROS names they are published under.

What Unitree states (https://www.unitree.com/H2-D/, checked 2026-11-29): a wide-angle
binocular camera in the head, HD cameras on the wrists, and on the Flagship chassis one
lidar, one depth camera, two ultrasonic and two collision sensors. Models, positions and
ROS topics of the chassis sensors are not published. Everything marked ASSUMED below is a
stand-in, to replace when the real values are known; topic names can also be remapped at
launch time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from h2d_skill.sim import model as M


@dataclass(frozen=True)
class Lidar2DSpec:
    """Planar scanning lidar (ASSUMED: model unknown; likely 2D, see README)."""

    angle_min: float = math.radians(-135)  # the column behind the lidar blocks the rear
    angle_max: float = math.radians(135)
    samples: int = 1081  # 0.25 degree steps
    rate: float = 10.0  # Hz
    range_min: float = 0.05
    range_max: float = 25.0
    noise: float = 0.01  # m, 1 sigma


@dataclass(frozen=True)
class CameraSpec:
    camera: str  # MuJoCo camera name
    resolution: tuple[int, int]  # height, width
    range_max: float = 6.0  # depth beyond this is reported as invalid (NaN)


@dataclass(frozen=True)
class UltrasonicSpec:
    field_of_view: float = math.radians(30)
    range_min: float = 0.03
    range_max: float = 2.0  # ASSUMED, typical for parking-type sensors


LIDAR = Lidar2DSpec()
CHASSIS_DEPTH_CAMERA = CameraSpec("chassis_depth", (240, 320))  # ASSUMED depth camera, downsampled
HEAD_CAMERA = CameraSpec("head", (240, 320))  # one eye of the binocular head camera
ULTRASONIC = UltrasonicSpec()

FRAMES = {
    "map": "map",
    "odom": "odom",
    "base": "base_link",
    "footprint": "base_footprint",
    "lidar": "laser",
    "imu": "imu_link",
    "chassis_depth": "chassis_depth_optical_frame",
    "head_camera": "head_camera_optical_frame",
    "ultrasonic_left": "ultrasonic_left",
    "ultrasonic_right": "ultrasonic_right",
}

# Standard Nav2 names. On the real robot remap them to Unitree's topics once known.
TOPICS = {
    "cmd_vel": "/cmd_vel",
    "odom": "/odom",
    "scan": "/scan",
    "imu": "/imu",
    "chassis_depth_image": "/chassis_depth/depth/image_raw",
    "chassis_depth_points": "/chassis_depth/points",
    "chassis_depth_info": "/chassis_depth/depth/camera_info",
    "head_image": "/head_camera/image_raw",
    "head_info": "/head_camera/camera_info",
    "ultrasonic_left": "/ultrasonic/left",
    "ultrasonic_right": "/ultrasonic/right",
    "bumper": "/bumper",
}

FLOOR_Z_IN_BASE = M.FLOOR_Z  # base_link sits on the wheel axle, above the floor

# MuJoCo cameras look along -z with y up; ROS optical frames look along +z with y down.
_MUJOCO_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


def _scene_group() -> np.ndarray:
    group = np.zeros(6, dtype=np.uint8)
    group[M.SCENE_GROUP] = 1
    return group


class Lidar2D:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, spec: Lidar2DSpec = LIDAR, seed: int = 0):
        self.model, self.data, self.spec = model, data, spec
        self.site = model.site("lidar").id
        self.angles = np.linspace(spec.angle_min, spec.angle_max, spec.samples)
        self._local = np.stack([np.cos(self.angles), np.sin(self.angles), np.zeros_like(self.angles)], axis=1)
        self._geomid = np.zeros(spec.samples, dtype=np.int32)
        self._dist = np.zeros(spec.samples)
        self._group = _scene_group()
        self.rng = np.random.default_rng(seed)

    def scan(self) -> np.ndarray:
        """Ranges in metres, one per angle; inf where nothing is hit within range."""
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        world = self._local @ rot.T
        mujoco.mj_multiRay(
            self.model, self.data, self.data.site_xpos[self.site].copy(), world.reshape(-1), self._group,
            1, -1, self._geomid, self._dist, None, self.spec.samples, self.spec.range_max,
        )
        ranges = self._dist + self.rng.normal(0.0, self.spec.noise, self.spec.samples)
        ranges[(self._geomid < 0) | (self._dist < self.spec.range_min)] = np.inf
        return ranges


def ultrasonic_range(model, data, side: str, spec: UltrasonicSpec = ULTRASONIC) -> float:
    """Nearest hit within a 5-ray cone; inf if none."""
    site = model.site(f"ultrasonic_{side}").id
    rot = data.site_xmat[site].reshape(3, 3)
    best = math.inf
    for a in np.linspace(-spec.field_of_view / 2, spec.field_of_view / 2, 5):
        direction = rot @ np.array([math.cos(a), math.sin(a), 0.0])
        geom = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(model, data, data.site_xpos[site].copy(), direction, _scene_group(), 1, -1, geom)
        if geom[0] >= 0 and spec.range_min <= dist <= spec.range_max:
            best = min(best, dist)
    return best


class DepthCamera:
    """RGB and metric depth from a MuJoCo camera, plus the matching point cloud.

    Cameras of the same resolution share one offscreen renderer: every renderer owns an
    OpenGL context, and switching between contexts costs more than the rendering itself.
    """

    _renderers: dict[tuple[int, int, int], mujoco.Renderer] = {}

    def __init__(self, model: mujoco.MjModel, spec: CameraSpec):
        self.model, self.spec = model, spec
        h, w = spec.resolution
        key = (id(model), h, w)
        if key not in DepthCamera._renderers:
            DepthCamera._renderers[key] = mujoco.Renderer(model, h, w)
        self._key = key
        fovy = math.radians(model.cam_fovy[model.camera(spec.camera).id])
        self.fy = self.fx = (h / 2) / math.tan(fovy / 2)
        self.cx, self.cy = (w - 1) / 2, (h - 1) / 2
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self._rays = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u, float)], axis=-1)

    def render(self, data: mujoco.MjData, rgb: bool = True, depth: bool = True):
        """Returns (rgb image or None, depth image in metres or None)."""
        renderer = DepthCamera._renderers[self._key]
        renderer.update_scene(data, camera=self.spec.camera)
        image = depth_image = None
        if depth:
            renderer.enable_depth_rendering()
            depth_image = renderer.render().astype(np.float32)
            depth_image[depth_image > self.spec.range_max] = np.nan
            renderer.disable_depth_rendering()
        if rgb:
            image = renderer.render().copy()
        return image, depth_image

    def points(self, depth: np.ndarray, stride: int = 4) -> np.ndarray:
        """Point cloud (N, 3) in the optical frame from a depth image, every `stride` pixels."""
        d = depth[::stride, ::stride]
        pts = self._rays[::stride, ::stride] * d[..., None]
        pts = pts.reshape(-1, 3)
        return pts[np.isfinite(pts).all(axis=1)].astype(np.float32)

    def close(self) -> None:
        renderer = DepthCamera._renderers.pop(self._key, None)
        if renderer is not None:
            renderer.close()


def sensor_poses(model: mujoco.MjModel, data: mujoco.MjData):
    """(frame, world position, world rotation) of each sensor, for the static transforms."""
    out = []
    for frame, site in (("lidar", "lidar"), ("imu", "imu"), ("ultrasonic_left", "ultrasonic_left"),
                        ("ultrasonic_right", "ultrasonic_right")):
        i = model.site(site).id
        out.append((FRAMES[frame], data.site_xpos[i].copy(), data.site_xmat[i].reshape(3, 3).copy()))
    for frame, spec in (("chassis_depth", CHASSIS_DEPTH_CAMERA), ("head_camera", HEAD_CAMERA)):
        i = model.camera(spec.camera).id
        out.append((FRAMES[frame], data.cam_xpos[i].copy(), data.cam_xmat[i].reshape(3, 3) @ _MUJOCO_TO_OPTICAL))
    return out
