"""The simulated H2-D behind the interfaces an agent needs: base, cameras, lidar, arms, lift.

`unitree_robotskills/unitree_gpt6/g1d_r1d_navigation` (README, "Porting to Other Robots") needs
a base driver (`send_command`), a camera (`get_latest_frame` -> JPEG) and lidar scans; the
manipulation tools of `agent_tools.py` add arms, hands, lift column and head. One thread owns
MuJoCo and its renderer and runs the simulation in real time; everything else talks to it
through commands and `call()`.

Frames: "robot frame" here means origin on the floor under the base centre, x forward,
y left, z up.
"""

from __future__ import annotations

import io
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.sim import sensors as S
from h2d_skill.sim.ik import ArmIK
from h2d_skill.training.envs import make_env

COMMAND_TIMEOUT = 0.5  # s without send_command before the base stops
CAMERA_SIZE = (480, 640)
SENSOR_EVERY = 3  # control periods between camera frames and lidar scans (10 Hz)
ARM_SPEED = 0.15  # m/s of the grasp point
HAND_TIME = 0.6  # s from open to closed
LIFT_SPEED = 0.10  # m/s (the URDF allows 0.2)
HEAD_SPEED = 1.0  # rad/s
LIFT_RANGE = (-0.45, 0.0)


class SimBackend:
    """Owns the simulation. MuJoCo and its renderer are only touched from the simulation thread."""

    def __init__(self, seed: int = 0, task: str = "navigate", video: str | None = None, log: str | None = None,
                 start_at: str | None = None):
        self.seed, self.task, self.start_at = seed, task, start_at
        self.video_path, self.log_path = video, log
        self._lock = threading.Lock()
        self._command = (0.0, 0.0)
        self._command_time = -math.inf
        self._frame: bytes | None = None
        self._frame_time: float | None = None
        self.n_frames = 0
        self._state: dict = {}
        self.scan_sink = None  # callable(angle_min, angle_increment, ranges), set by the launcher
        self._calls: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        # Manipulation goals, written by tools and read by the simulation thread.
        self.arm_goal: dict[str, np.ndarray | None] = {s: None for s in C.SIDES}  # robot frame
        self.closure_goal = {s: 0.0 for s in C.SIDES}
        self.lift_goal = 0.0
        self.head_goal = 0.2

    # ------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="h2d-sim", daemon=True)
            self._thread.start()

    def wait_ready(self, timeout: float = 60.0) -> bool:
        return self._ready.wait(timeout) and self.error is None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.error is None and not self._stop.is_set()

    def set_command(self, forward: float, turn: float) -> None:
        with self._lock:
            self._command = (float(forward), float(turn))
            self._command_time = time.monotonic()

    def call(self, fn, timeout: float = 10.0):
        """Runs `fn(sim)` on the simulation thread, between two control periods, and returns its result."""
        done, box = threading.Event(), {}
        self._calls.put((fn, done, box))
        if not done.wait(timeout):
            raise TimeoutError("the simulation did not answer")
        if "error" in box:
            raise box["error"]
        return box["value"]

    # ----------------------------------------------------------- readings
    def frame(self) -> tuple[bytes | None, float | None, int]:
        with self._lock:
            return self._frame, self._frame_time, self.n_frames

    def state(self) -> dict:
        """Ground truth, for tests, logs and the video overlay: not something the agent may read."""
        with self._lock:
            return dict(self._state)

    # --------------------------------------------------------------- loop
    def _run(self) -> None:
        try:
            sim = _Sim(self)
        except Exception as exc:  # the caller sees it through `error` and `ready`
            self.error = f"{type(exc).__name__}: {exc}"
            self._ready.set()
            return
        period, tick = 1.0 / C.FPS, 0
        next_tick = time.perf_counter()
        try:
            while not self._stop.is_set():
                while not self._calls.empty():
                    fn, done, box = self._calls.get_nowait()
                    try:
                        box["value"] = fn(sim)
                    except Exception as exc:
                        box["error"] = exc
                    done.set()
                with self._lock:
                    fresh = time.monotonic() - self._command_time < COMMAND_TIMEOUT
                    forward, turn = self._command if fresh else (0.0, 0.0)
                sim.step(forward, turn)
                if tick % SENSOR_EVERY == 0:
                    sim.publish(tick)
                    self._ready.set()
                tick += 1
                next_tick += period
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.perf_counter()
        finally:
            sim.close()


class _Sim:
    """Everything that touches MuJoCo; lives on the simulation thread."""

    def __init__(self, backend: SimBackend):
        self.b = backend
        self.env = make_env(backend.task, image_size=CAMERA_SIZE)
        self.env.reset(seed=backend.seed)
        env = self.env
        if backend.start_at:  # wiring checks: skip the drive
            pose = env.shelf_pose if backend.start_at == "shelf" else env.goal
            env.data.qpos[env._base_qpos] = pose
            env._settle()
        self.lidar = S.Lidar2D(env.model, env.data)
        self.ik = {s: ArmIK(env.model, s) for s in C.SIDES}
        self.home_quat = {s: self.ik[s].pose()[1] for s in C.SIDES}
        self.arm_target: dict[str, np.ndarray | None] = {s: None for s in C.SIDES}  # robot frame, moving
        self.closure = {s: 0.0 for s in C.SIDES}
        self.lift = env.held_joint("waist_heave_joint")
        self.head = env.held_joint("head_pitch_joint")
        backend.head_goal = self.head
        self.start_pose = env.base_pose().tolist()
        self.depth = {cam: S.DepthCamera(env.model, S.CameraSpec(cam, CAMERA_SIZE, range_max=8.0)) for cam in C.CAMERAS}
        self._arm_dofs = np.concatenate([self.ik[s].qadr for s in C.SIDES])
        self._video = self._stream = None
        self._view = mujoco.Renderer(env.model, 360, 480) if backend.video_path else None
        self._log = open(backend.log_path, "w") if backend.log_path else None

    # ------------------------------------------------------------ frames
    def to_robot(self, world) -> np.ndarray:
        x, y, yaw = self.env.base_pose()
        dx, dy = world[0] - x, world[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * dx + s * dy, -s * dx + c * dy, world[2] - M.FLOOR_Z])

    def to_world(self, robot) -> np.ndarray:
        return self.env.to_world((robot[0], robot[1], robot[2] + M.FLOOR_Z))

    def grasp_point(self, side: str) -> np.ndarray:
        site = self.env.model.site(f"{side}_grasp").id
        return self.to_robot(self.env.data.site_xpos[site])

    def hand_force(self, side: str) -> float:
        """Total normal force (N) on the fingers and palm of one hand, like a tactile reading."""
        m, d = self.env.model, self.env.data
        force, total = np.zeros(6), 0.0
        for i, con in enumerate(d.contact[: d.ncon]):
            names = (m.body(m.geom_bodyid[con.geom1]).name, m.body(m.geom_bodyid[con.geom2]).name)
            if any(n.startswith(f"{side}_hand_") for n in names) and not all("_hand_" in n for n in names):
                mujoco.mj_contactForce(m, d, i, force)
                total += force[0]
        return total

    # -------------------------------------------------------------- step
    def step(self, forward: float, turn: float) -> None:
        env, b, dt = self.env, self.b, 1.0 / C.FPS
        rise = float(np.clip(np.clip(b.lift_goal, *LIFT_RANGE) - self.lift, -LIFT_SPEED * dt, LIFT_SPEED * dt))
        self.lift += rise
        if rise:  # the hands ride on the column: their targets move with it
            for side in C.SIDES:
                if b.arm_goal[side] is not None and self.arm_target[side] is not None:
                    b.arm_goal[side] = b.arm_goal[side] + (0.0, 0.0, rise)
                    self.arm_target[side] = self.arm_target[side] + (0.0, 0.0, rise)
        self.head += float(np.clip(b.head_goal - self.head, -HEAD_SPEED * dt, HEAD_SPEED * dt))
        env.set_held_joint("waist_heave_joint", self.lift)
        env.set_held_joint("head_pitch_joint", self.head)

        action = env.home_action()
        action[C.BASE_SLICE] = (forward, turn)
        yaw = env.base_pose()[2]
        turn_quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        for side in C.SIDES:
            goal = b.arm_goal[side]
            if goal is not None:
                ik = self.ik[side]
                if self.arm_target[side] is None:  # first command: start from where the hand is
                    ik.sync(env.data.qpos)
                    self.arm_target[side] = self.grasp_point(side)
                delta = np.asarray(goal, float) - self.arm_target[side]
                distance = float(np.linalg.norm(delta))
                if distance > 1e-9:
                    self.arm_target[side] = self.arm_target[side] + delta * min(1.0, ARM_SPEED * dt / distance)
                arm_q = ik.data.qpos[ik.qadr].copy()  # keep the IK seed, follow base and lift
                ik.data.qpos[:] = env.data.qpos
                ik.data.qpos[ik.qadr] = arm_q
                quat = np.zeros(4)
                mujoco.mju_mulQuat(quat, turn_quat, self.home_quat[side])
                action[C.ARM_SLICE[side]], _ = ik.solve(self.to_world(self.arm_target[side]), quat, iters=10)
            step = dt / HAND_TIME
            self.closure[side] += float(np.clip(b.closure_goal[side] - self.closure[side], -step, step))
            c = self.closure[side]
            action[C.HAND_SLICE[side]] = (1 - c) * np.array(C.HAND_OPEN[side]) + c * np.array(C.HAND_CLOSED[side])
        self.success = env.simulate(action)

    # ----------------------------------------------------------- outputs
    def publish(self, tick: int) -> None:
        env, b = self.env, self.b
        head = env._render_camera("head")
        buffer = io.BytesIO()
        Image.fromarray(head).save(buffer, "JPEG", quality=85)
        can = env.can_pos
        state = {
            "time": round(float(env.data.time), 2), "start_pose": self.start_pose,
            "pose": env.base_pose().tolist(), "velocity": env.base_velocity().tolist(),
            "collisions": env.robot_collisions(), "task_success": bool(self.success),
            "can_robot_frame": self.to_robot(can).round(3).tolist(),
            "can_upright": bool(env.data.xmat[env._can_body].reshape(3, 3)[2, 2] > 0.95),
            "can_to_target_m": round(float(np.linalg.norm(can[:2] - env.target_pos[:2])), 3),
            "lift": round(self.lift, 3), "grip_n": {s: round(self.hand_force(s), 1) for s in C.SIDES},
        }
        if hasattr(env, "goal_error"):
            distance, heading = env.goal_error()
            state.update(goal=env.goal.tolist(), goal_distance_m=distance, goal_heading_rad=heading)
        with b._lock:
            b._frame, b._frame_time = buffer.getvalue(), time.monotonic()
            b.n_frames += 1
            b._state = state
        if b.scan_sink is not None:
            spec = self.lidar.spec
            b.scan_sink(spec.angle_min, (spec.angle_max - spec.angle_min) / (spec.samples - 1), self.lidar.scan().tolist())
        if self._log is not None and tick % C.FPS == 0:
            self._log.write(json.dumps(state) + "\n")
            self._log.flush()
        if self._view is not None:
            self._record(head)

    def _record(self, head: np.ndarray) -> None:
        import av

        x, y, yaw = self.env.base_pose()
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw), 0.75)
        cam.distance, cam.azimuth, cam.elevation = 3.2, math.degrees(yaw) + 150, -22
        self._view.update_scene(self.env.data, camera=cam)
        frame = np.concatenate([self._view.render(), np.array(Image.fromarray(head).resize((480, 360)))], axis=1)
        if self._video is None:
            Path(self.b.video_path).parent.mkdir(parents=True, exist_ok=True)
            self._video = av.open(self.b.video_path, "w")
            self._stream = self._video.add_stream("libx264", rate=C.FPS // SENSOR_EVERY)
            self._stream.width, self._stream.height, self._stream.pix_fmt = frame.shape[1], frame.shape[0], "yuv420p"
        for packet in self._stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self._video.mux(packet)

    def close(self) -> None:
        if self._video is not None:
            for packet in self._stream.encode():
                self._video.mux(packet)
            self._video.close()
        if self._log is not None:
            self._log.close()
        for camera in self.depth.values():
            camera.close()
        self.env.close()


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
