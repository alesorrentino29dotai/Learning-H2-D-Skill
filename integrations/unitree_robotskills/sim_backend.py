"""The simulated H2-D behind the three interfaces that Unitree's navigation skill asks of a robot.

`unitree_robotskills/unitree_gpt6/g1d_r1d_navigation` (README, "Porting to Other Robots") needs
a base driver (`send_command`), a camera (`get_latest_frame` -> JPEG) and lidar scans. Here the
MuJoCo navigation environment provides all three, in real time, from one thread.
"""

from __future__ import annotations

import io
import math
import os
import threading
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image

from h2d_skill.sim import constants as C
from h2d_skill.sim import sensors as S
from h2d_skill.training.envs import H2DNavigateEnv

COMMAND_TIMEOUT = 0.5  # s without send_command before the base stops
CAMERA_SIZE = (480, 640)
SENSOR_EVERY = 3  # control periods between camera frames and lidar scans (10 Hz)


class SimBackend:
    """Owns the simulation. MuJoCo and its renderer are only touched from the simulation thread."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._lock = threading.Lock()
        self._command = (0.0, 0.0)
        self._command_time = -math.inf
        self._frame: bytes | None = None
        self._frame_time: float | None = None
        self.n_frames = 0
        self._state: dict = {}
        self.scan_sink = None  # callable(angle_min, angle_increment, ranges), set by the launcher
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    # ------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="h2d-sim", daemon=True)
            self._thread.start()

    def wait_ready(self, timeout: float = 30.0) -> bool:
        return self._ready.wait(timeout) and self.error is None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.error is None and not self._stop.is_set()

    def set_command(self, forward: float, turn: float) -> None:
        with self._lock:
            self._command = (float(forward), float(turn))
            self._command_time = time.monotonic()

    # ----------------------------------------------------------- readings
    def frame(self) -> tuple[bytes | None, float | None, int]:
        with self._lock:
            return self._frame, self._frame_time, self.n_frames

    def state(self) -> dict:
        """Ground truth, for tests and logs: not something the agent may read."""
        with self._lock:
            return dict(self._state)

    # --------------------------------------------------------------- loop
    def _run(self) -> None:
        try:
            env = H2DNavigateEnv(image_size=CAMERA_SIZE)
            env.reset(seed=self.seed)
            lidar = S.Lidar2D(env.model, env.data)
        except Exception as exc:  # the caller sees it through `error` and `ready`
            self.error = f"{type(exc).__name__}: {exc}"
            self._ready.set()
            return
        start_pose = env.base_pose().tolist()
        spec = lidar.spec
        increment = (spec.angle_max - spec.angle_min) / (spec.samples - 1)
        period, tick = 1.0 / C.FPS, 0
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            with self._lock:
                fresh = time.monotonic() - self._command_time < COMMAND_TIMEOUT
                forward, turn = self._command if fresh else (0.0, 0.0)
            action = env.home_action()
            action[C.BASE_SLICE] = (forward, turn)
            success = env.simulate(action)
            if tick % SENSOR_EVERY == 0:
                buffer = io.BytesIO()
                Image.fromarray(env._render_camera("head")).save(buffer, "JPEG", quality=85)
                distance, heading = env.goal_error()
                with self._lock:
                    self._frame, self._frame_time = buffer.getvalue(), time.monotonic()
                    self.n_frames += 1
                    self._state = {
                        "start_pose": start_pose, "pose": env.base_pose().tolist(), "velocity": env.base_velocity().tolist(),
                        "goal": env.goal.tolist(), "goal_distance_m": distance, "goal_heading_rad": heading,
                        "collisions": env.robot_collisions(), "at_table": bool(success), "time": env.data.time,
                    }
                if self.scan_sink is not None:
                    self.scan_sink(spec.angle_min, increment, lidar.scan().tolist())
                self._ready.set()
            tick += 1
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
        env.close()


class SimRobot:
    """Base driver with the interface of the skill's RobotController."""

    def __init__(self, backend: SimBackend, profile):
        self.backend = backend
        self.profile = profile
        self.model = profile.model
        self.dt = 1.0 / profile.rate_hz

    @property
    def connected(self) -> bool:
        return self.backend.ready

    @property
    def odom(self) -> dict:
        """Pose relative to where the robot started, as wheel odometry would report it."""
        state = self.backend.state()
        if "pose" not in state:
            return {}
        x0, y0, yaw0 = state["start_pose"]
        dx, dy = state["pose"][0] - x0, state["pose"][1] - y0
        c, s = math.cos(yaw0), math.sin(yaw0)
        yaw = (state["pose"][2] - yaw0 + math.pi) % (2 * math.pi) - math.pi
        return {"position": [c * dx + s * dy, -s * dx + c * dy], "yaw": yaw}

    def send_command(self, vx=0.0, vy=0.0, ang_z=0.0, **_ignored) -> None:
        """Differential drive: `vy` and the humanoid-only arguments are ignored."""
        self.backend.set_command(vx, ang_z)

    def start_publisher(self) -> None:
        self.backend.start()

    def wait_for_data(self) -> None:
        self.backend.wait_ready()

    def stop_publisher(self) -> None:
        self.backend.stop()


class SimCamera:
    """Head camera with the interface of the skill's CameraStream (monocular JPEG frames)."""

    binocular = False

    def __init__(self, backend: SimBackend, max_frame_age_s: float = 1.0):
        self.backend = backend
        self.max_frame_age_s = max_frame_age_s

    @property
    def connected(self) -> bool:
        return self.backend.ready and self.backend.frame()[0] is not None

    @property
    def error(self):
        return self.backend.error

    @property
    def n_recv(self) -> int:
        return self.backend.frame()[2]

    def get_latest_frame(self):
        return self.backend.frame()[0]

    def snapshot(self) -> dict:
        raw, received_at, count = self.backend.frame()
        age = None if received_at is None else time.monotonic() - received_at
        return {"raw": raw, "source_frame_seq": count, "received_at": received_at,
                "frame_age_ms": None if age is None else round(age * 1000, 1),
                "fresh": age is not None and 0 <= age <= self.max_frame_age_s}

    def start(self) -> None:
        self.backend.start()

    def stop(self) -> None:  # the robot driver owns the backend
        pass
