"""Gymnasium environments for the simulated H2-D with Dex3 hands.

- H2DPickPlaceEnv: base parked at a table, pick the red can and place it on the green target.
- H2DNavigateEnv: room with obstacles, drive to the table and stop in front of it.

Both share the 30-dim state and action of `constants`, so one policy can be trained on both.
"""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.sim.base import BaseResponse
from h2d_skill.sim.ik import ArmIK

N_SUBSTEPS = round(1.0 / (C.FPS * M.TIMESTEP))
# Grasp-point position of the retracted "home" pose, in the robot frame (y mirrored for the right arm).
HOME_GRASP_POS = (0.28, 0.20, 1.12)
# Distance from the base origin to the centre of the table when the robot stands at it.
TABLE_STANDOFF = M.TABLE_CENTER_XY[0]


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class H2DEnv(gym.Env):
    """Shared machinery: model, state, action, cameras, base. Subclasses set up the task."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": C.FPS}
    scene = "tabletop"
    task = C.TASK

    def __init__(
        self,
        image_size: tuple[int, int] = (240, 320),
        max_episode_steps: int = 400,
        render_mode: str = "rgb_array",
        teleop_targets: bool = False,
        held_joints: dict[str, float] | None = None,
    ):
        self.model = M.build_model(self.scene, teleop_targets)
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self._renderer: mujoco.Renderer | None = None
        self._steps = 0
        self.base_response = BaseResponse(1.0 / C.FPS)

        m = self.model
        held = {**C.HELD_JOINTS, **(held_joints or {})}
        self._qpos = M.joint_qpos_addr(m, C.JOINT_NAMES)
        self._act = M.actuator_ids(m, C.JOINT_NAMES)
        self._held_act = M.actuator_ids(m, list(held))
        self._held_qpos = M.joint_qpos_addr(m, list(held))
        self._held_names = list(held)
        self._held_default = np.array(list(held.values()))
        self._held_target = self._held_default.copy()
        self._base_qpos = M.joint_qpos_addr(m, C.BASE_JOINTS)
        self._base_dof = M.joint_dof_addr(m, C.BASE_JOINTS)
        self._base_act = M.actuator_ids(m, C.BASE_JOINTS)
        self._wheel_act = M.actuator_ids(m, C.WHEEL_JOINTS)
        self._can_qpos = m.joint("can_free").qposadr[0]
        self._can_body = m.body("can").id
        self._can_geom = m.geom("can").id
        self._target_mocap = m.body("target").mocapid[0]
        self._table_mocap = m.body("table").mocapid[0]
        self._hand_geoms = {
            g for g in range(m.ngeom) if "_hand_" in m.body(m.geom_bodyid[g]).name and m.geom_conaffinity[g]
        }
        robot_root = m.body("base_link").id
        self._robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == m.body_rootid[robot_root]}

        home = np.zeros(C.ACTION_DIM)
        for side in C.SIDES:
            ik = ArmIK(m, side)
            _, quat = ik.pose()
            x, y, z = HOME_GRASP_POS
            home[C.ARM_SLICE[side]], err = ik.solve(np.array([x, y if side == "left" else -y, z]), quat, iters=300)
            if err > 1e-3:
                raise RuntimeError(f"home pose unreachable for the {side} arm (error {err:.4f} m)")
            home[C.HAND_SLICE[side]] = C.HAND_OPEN[side]
        self._home = home.astype(np.float32)

        limits = np.array([m.jnt_range[m.joint(n).id] for n in C.JOINT_NAMES], dtype=np.float32)
        base_limit = np.array([C.BASE_MAX_SPEED, C.BASE_MAX_TURN], dtype=np.float32)
        self.action_space = gym.spaces.Box(
            np.concatenate([limits[:, 0], -base_limit]), np.concatenate([limits[:, 1], base_limit]), dtype=np.float32
        )
        h, w = image_size
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (C.ACTION_DIM,), np.float32),
                "pixels": gym.spaces.Dict(
                    {cam: gym.spaces.Box(0, 255, (h, w, 3), np.uint8) for cam in C.CAMERAS}
                ),
            }
        )

    # ------------------------------------------------------------------ state
    def base_pose(self) -> np.ndarray:
        """(x, y, yaw) of the base in the world."""
        return self.data.qpos[self._base_qpos].copy()

    def base_velocity(self) -> np.ndarray:
        """(forward speed, turn rate) of the base, in the robot frame."""
        vx, vy, wz = self.data.qvel[self._base_dof]
        yaw = self.data.qpos[self._base_qpos[2]]
        return np.array([vx * math.cos(yaw) + vy * math.sin(yaw), wz])

    def state(self) -> np.ndarray:
        return np.concatenate([self.data.qpos[self._qpos], self.base_velocity()]).astype(np.float32)

    def to_world(self, local_xyz) -> np.ndarray:
        """Robot-frame point to world frame."""
        x, y, yaw = self.base_pose()
        lx, ly, lz = local_xyz
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([x + c * lx - s * ly, y + s * lx + c * ly, lz])

    @property
    def can_pos(self) -> np.ndarray:
        return self.data.xpos[self._can_body].copy()

    @property
    def target_pos(self) -> np.ndarray:
        return self.data.mocap_pos[self._target_mocap].copy()

    def can_contact_force(self) -> float:
        """Total normal force (N) that the robot exerts on the can."""
        force, total = np.zeros(6), 0.0
        for i, con in enumerate(self.data.contact[: self.data.ncon]):
            if self._can_geom in (con.geom1, con.geom2):
                other = con.geom2 if con.geom1 == self._can_geom else con.geom1
                if self.model.geom_bodyid[other] in self._robot_bodies:
                    mujoco.mj_contactForce(self.model, self.data, i, force)
                    total += force[0]
        return total

    def robot_collisions(self) -> int:
        """Contacts between the robot and the static scene (walls, obstacles, table)."""
        count = 0
        for con in self.data.contact[: self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[con.geom1], self.model.geom_bodyid[con.geom2]
            robot1, robot2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if robot1 != robot2 and self._can_body not in (b1, b2):
                count += 1
        return count

    def _can_touches_hand(self) -> bool:
        for con in self.data.contact[: self.data.ncon]:
            pair = {con.geom1, con.geom2}
            if self._can_geom in pair and pair & self._hand_geoms:
                return True
        return False

    def _render_camera(self, camera: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self.image_size)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def _obs(self) -> dict:
        return {
            "agent_pos": self.state(),
            "pixels": {cam: self._render_camera(cam) for cam in C.CAMERAS},
        }

    # -------------------------------------------------------------- actuation
    def _apply_action(self, action: np.ndarray) -> None:
        action = np.clip(action, self.action_space.low, self.action_space.high)
        d = self.data
        d.ctrl[self._act] = action[C.JOINT_SLICE]
        d.ctrl[self._held_act] = self._held_target
        forward, turn = self.base_response.step(*action[C.BASE_SLICE])
        yaw = d.qpos[self._base_qpos[2]]
        d.ctrl[self._base_act] = (forward * math.cos(yaw), forward * math.sin(yaw), turn)
        d.ctrl[self._wheel_act] = (
            (forward - turn * C.WHEEL_HALF_TRACK) / C.WHEEL_RADIUS,
            (forward + turn * C.WHEEL_HALF_TRACK) / C.WHEEL_RADIUS,
        )

    def home_action(self) -> np.ndarray:
        return self._home.copy()

    def set_held_joint(self, name: str, value: float) -> None:
        """Moves the target of a held joint (lift column, waist pitch, head), within its range."""
        index = self._held_names.index(name)
        low, high = self.model.jnt_range[self.model.joint(name).id]
        self._held_target[index] = float(np.clip(value, low, high))

    def held_joint(self, name: str) -> float:
        """Measured position of a held joint."""
        return float(self.data.qpos[self._held_qpos[self._held_names.index(name)]])

    def _place_robot(self, x: float, y: float, yaw: float) -> None:
        d = self.data
        self._held_target = self._held_default.copy()
        d.qpos[self._base_qpos] = (x, y, yaw)
        d.qpos[self._held_qpos] = self._held_target
        d.qpos[self._qpos] = self._home[C.JOINT_SLICE]

    def _settle(self) -> None:
        self.base_response.reset()
        self._apply_action(self._home)
        mujoco.mj_step(self.model, self.data, 5 * N_SUBSTEPS)
        self._steps = 0

    def is_success(self) -> bool:
        raise NotImplementedError

    def simulate(self, action) -> bool:
        """Applies one action for one control period, without rendering; returns success."""
        self._apply_action(np.asarray(action, dtype=np.float64))
        mujoco.mj_step(self.model, self.data, N_SUBSTEPS)
        self._steps += 1
        return self.is_success()

    def step(self, action):
        success = self.simulate(action)
        truncated = self._steps >= self.max_episode_steps
        info = {"is_success": success, "collisions": self.robot_collisions()}
        return self._obs(), float(success), success, truncated, info

    def render(self):
        return self._render_camera("head")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ---------------------------------------------------------------- pick and place
# Can spawn area for the left arm (mirrored in y for the right arm), robot frame.
CAN_X = (0.40, 0.48)
CAN_Y = (0.16, 0.30)
TARGET_X = (0.40, 0.46)
TARGET_Y = (-0.04, 0.04)
SUCCESS_RADIUS = 0.04


class H2DPickPlaceEnv(H2DEnv):
    """Base parked at the table: pick the red can and place it on the green target."""

    scene = "tabletop"
    task = C.TASK

    def __init__(self, *args, sides: tuple[str, ...] = C.SIDES, **kwargs):
        super().__init__(*args, **kwargs)
        self.sides = tuple(sides)
        self.side = self.sides[0]

    def is_success(self) -> bool:
        can = self.can_pos
        on_target = np.linalg.norm(can[:2] - self.target_pos[:2]) < SUCCESS_RADIUS
        resting = abs(can[2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)) < 0.01
        upright = self.data.xmat[self._can_body].reshape(3, 3)[2, 2] > 0.95
        return bool(on_target and resting and upright and not self._can_touches_hand())

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)
        d = self.data

        self.side = options.get("side") or self.sides[rng.integers(len(self.sides))]
        sign = 1.0 if self.side == "left" else -1.0
        can_xy = options.get("can_xy")
        if can_xy is None:
            can_xy = (rng.uniform(*CAN_X), sign * rng.uniform(*CAN_Y))
        target_xy = options.get("target_xy")
        if target_xy is None:
            target_xy = (rng.uniform(*TARGET_X), rng.uniform(*TARGET_Y))

        self._place_robot(0.0, 0.0, 0.0)
        d.mocap_pos[self._table_mocap] = (*M.TABLE_CENTER_XY, 0.0)
        d.qpos[self._can_qpos : self._can_qpos + 3] = (*can_xy, M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)
        d.qpos[self._can_qpos + 3 : self._can_qpos + 7] = (1, 0, 0, 0)
        d.mocap_pos[self._target_mocap] = (*target_xy, M.TABLE_TOP_Z + 0.001)
        self._settle()
        return self._obs(), {"is_success": False, "side": self.side}


# ------------------------------------------------------------------ navigation
# Room geometry, world frame.
ROOM_X = (M.ROOM_CENTER[0] - M.ROOM_HALF[0], M.ROOM_CENTER[0] + M.ROOM_HALF[0])
ROOM_Y = (M.ROOM_CENTER[1] - M.ROOM_HALF[1], M.ROOM_CENTER[1] + M.ROOM_HALF[1])
ROBOT_RADIUS = 0.45  # footprint of base and tucked arms, for spawning and planning
OBSTACLE_HALF = (0.15, 0.35)
NAV_GOAL_TOLERANCE = 0.10  # m
NAV_HEADING_TOLERANCE = math.radians(10)
NAV_STOP_SPEED = (0.05, 0.1)  # m/s, rad/s


class H2DNavigateEnv(H2DEnv):
    """Room with box obstacles: drive to the table and stop in front of it, facing it.

    The goal pose puts the robot where H2DPickPlaceEnv starts, relative to the table, so
    that the two tasks can be chained.
    """

    scene = "room"
    task = C.NAV_TASK

    def __init__(self, *args, max_episode_steps: int = 900, **kwargs):
        # Head pitched less than in pick and place, to see ahead.
        kwargs.setdefault("held_joints", {"head_pitch_joint": 0.2})
        super().__init__(*args, max_episode_steps=max_episode_steps, **kwargs)
        m = self.model
        self._obstacle_mocap = [m.body(f"obstacle_{i}").mocapid[0] for i in range(M.N_OBSTACLES)]
        self._obstacle_geom = [m.geom(f"obstacle_{i}").id for i in range(M.N_OBSTACLES)]
        self.goal = np.zeros(3)  # x, y, yaw
        self.table_yaw = 0.0
        # Axis-aligned rectangles (cx, cy, hx, hy) of everything static the robot must avoid.
        self.obstacles: list[tuple[float, float, float, float]] = []
        self.table_rect = (0.0, 0.0, 0.0, 0.0)

    def _set_obstacle(self, i: int, cx: float, cy: float, hx: float, hy: float, hz: float) -> None:
        m, g = self.model, self._obstacle_geom[i]
        m.geom_size[g] = (hx, hy, hz)
        m.geom_pos[g] = (0, 0, M.FLOOR_Z + hz)
        m.geom_rbound[g] = math.sqrt(hx * hx + hy * hy + hz * hz)
        m.geom_aabb[g] = (0, 0, 0, hx, hy, hz)
        self.data.mocap_pos[self._obstacle_mocap[i]] = (cx, cy, 0.0)

    def _sample_layout(self, rng) -> tuple[np.ndarray, np.ndarray] | None:
        # Table against a wall (east, north or south), robot facing the wall at the goal.
        wall = rng.integers(3)
        along = rng.uniform(-M.ROOM_HALF[1] + 1.0, M.ROOM_HALF[1] - 1.0)
        th = M.TABLE_HALF[0] + 0.02
        if wall == 0:
            table_xy, yaw = np.array([ROOM_X[1] - th, along]), 0.0
        elif wall == 1:
            table_xy, yaw = np.array([M.ROOM_CENTER[0] + along, ROOM_Y[1] - th]), math.pi / 2
        else:
            table_xy, yaw = np.array([M.ROOM_CENTER[0] + along, ROOM_Y[0] + th]), -math.pi / 2
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        goal = np.array([*(table_xy - TABLE_STANDOFF * direction), yaw])
        hx, hy = (M.TABLE_HALF[0], M.TABLE_HALF[1]) if wall == 0 else (M.TABLE_HALF[1], M.TABLE_HALF[0])
        table_rect = (*table_xy, hx, hy)

        margin = ROBOT_RADIUS + 0.1
        start = None
        for _ in range(100):
            xy = np.array([rng.uniform(ROOM_X[0] + margin, ROOM_X[1] - margin),
                           rng.uniform(ROOM_Y[0] + margin, ROOM_Y[1] - margin)])
            if np.linalg.norm(xy - goal[:2]) > 2.5 and _clearance(xy, [table_rect]) > margin:
                start = np.array([*xy, rng.uniform(-math.pi, math.pi)])
                break
        if start is None:
            return None

        obstacles = []
        approach = goal[:2] - 0.7 * direction  # keep the last stretch in front of the table free
        for _ in range(200):
            if len(obstacles) == M.N_OBSTACLES:
                break
            hx_o, hy_o = rng.uniform(*OBSTACLE_HALF, size=2)
            c = np.array([rng.uniform(ROOM_X[0] + hx_o, ROOM_X[1] - hx_o),
                          rng.uniform(ROOM_Y[0] + hy_o, ROOM_Y[1] - hy_o)])
            rect = (*c, hx_o, hy_o)
            if (_clearance(start[:2], [rect]) > margin + 0.3 and _clearance(approach, [rect]) > margin + 0.3
                    and _clearance(goal[:2], [rect]) > margin + 0.3
                    and all(_rect_gap(rect, r) > 2 * ROBOT_RADIUS + 0.1 for r in obstacles)
                    and _rect_gap(rect, table_rect) > 2 * ROBOT_RADIUS + 0.1):
                obstacles.append(rect)
        if len(obstacles) < M.N_OBSTACLES:
            return None
        self.table_yaw, self.table_rect, self.obstacles = yaw, table_rect, obstacles
        return start, goal

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        layout = None
        while layout is None:
            layout = self._sample_layout(rng)
        start, self.goal = layout

        tx, ty = self.table_rect[:2]
        yaw = self.table_yaw
        d.mocap_pos[self._table_mocap] = (tx, ty, 0.0)
        d.mocap_quat[self._table_mocap] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        for i, (cx, cy, hx, hy) in enumerate(self.obstacles):
            self._set_obstacle(i, cx, cy, hx, hy, rng.uniform(0.3, 0.6))
        # The can and the green target stand on the table, ready for the pick-and-place task.
        c, s = math.cos(yaw), math.sin(yaw)
        local_can = (-0.15, rng.uniform(-0.25, 0.25))
        d.qpos[self._can_qpos : self._can_qpos + 3] = (
            tx + c * local_can[0] - s * local_can[1], ty + s * local_can[0] + c * local_can[1],
            M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT,
        )
        d.qpos[self._can_qpos + 3 : self._can_qpos + 7] = (1, 0, 0, 0)
        d.mocap_pos[self._target_mocap] = (tx - 0.15 * c, ty - 0.15 * s, M.TABLE_TOP_Z + 0.001)

        self._place_robot(*start)
        self._settle()
        return self._obs(), {"is_success": False, "start": start.copy(), "goal": self.goal.copy()}

    def goal_error(self) -> tuple[float, float]:
        pose = self.base_pose()
        return float(np.linalg.norm(pose[:2] - self.goal[:2])), abs(wrap_angle(pose[2] - self.goal[2]))

    def is_success(self) -> bool:
        distance, heading = self.goal_error()
        v, w = self.base_velocity()
        return bool(
            distance < NAV_GOAL_TOLERANCE and heading < NAV_HEADING_TOLERANCE
            and abs(v) < NAV_STOP_SPEED[0] and abs(w) < NAV_STOP_SPEED[1]
        )


# ----------------------------------------------------------- fetch and deliver
SHELF_STANDOFF = M.SHELF_HALF[0] + 0.05 + 0.30  # base centre to shelf centre: base front 5 cm from the shelf
SHELF_CAN_DEPTH = 0.09  # can centre behind the front edge of the board


class H2DFetchEnv(H2DNavigateEnv):
    """Fetch the can from the low board of a shelf and stand it on the green target on the table.

    Loco-manipulation with the lift: the board is out of reach unless the column is lowered,
    and the can has to stay in the hand while the base drives across the room. There is no
    scripted expert for this task yet.
    """

    task = "fetch the red can from the low shelf and put it on the green target on the table"

    def __init__(self, *args, max_episode_steps: int = 5400, **kwargs):
        super().__init__(*args, max_episode_steps=max_episode_steps, **kwargs)
        self._shelf_mocap = self.model.body("shelf").mocapid[0]
        self.shelf_rect = (0.0, 0.0, 0.0, 0.0)
        self.shelf_yaw = 0.0
        self.shelf_pose = np.zeros(3)  # where the base stands to reach into the shelf

    def _sample_layout(self, rng):
        layout = super()._sample_layout(rng)
        if layout is None:
            return None
        start, goal = layout
        # Shelf against a wall other than the table's.
        walls = [w for w in (0.0, math.pi / 2, -math.pi / 2) if abs(wrap_angle(w - self.table_yaw)) > 0.1]
        yaw = walls[rng.integers(len(walls))]
        along = rng.uniform(-M.ROOM_HALF[1] + 1.0, M.ROOM_HALF[1] - 1.0)
        depth = M.SHELF_HALF[0] + 0.02
        if yaw == 0.0:
            centre, half = np.array([ROOM_X[1] - depth, along]), M.SHELF_HALF
        else:
            y = ROOM_Y[1] - depth if yaw > 0 else ROOM_Y[0] + depth
            centre, half = np.array([M.ROOM_CENTER[0] + along, y]), M.SHELF_HALF[::-1]
        rect = (*centre, *half)
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        stand = centre - SHELF_STANDOFF * direction
        approach = stand - 0.6 * direction
        margin = ROBOT_RADIUS + 0.1
        if (_rect_gap(rect, self.table_rect) < 2 * ROBOT_RADIUS + 0.3
                or _clearance(start[:2], [rect]) < margin + 0.3
                or any(_rect_gap(rect, o) < 2 * ROBOT_RADIUS + 0.1 for o in self.obstacles)
                or _clearance(stand, self.obstacles) < margin + 0.2
                or _clearance(approach, self.obstacles) < margin + 0.2):
            return None
        self.shelf_rect, self.shelf_yaw = rect, yaw
        self.shelf_pose = np.array([*stand, yaw])
        return start, goal

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        d, rng = self.data, self.np_random
        cx, cy = self.shelf_rect[:2]
        yaw = self.shelf_yaw
        c, s = math.cos(yaw), math.sin(yaw)
        d.mocap_pos[self._shelf_mocap] = (cx, cy, 0.0)
        d.mocap_quat[self._shelf_mocap] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        local = (-(M.SHELF_HALF[0] - SHELF_CAN_DEPTH), rng.uniform(-0.15, 0.15))
        d.qpos[self._can_qpos : self._can_qpos + 3] = (
            cx + c * local[0] - s * local[1], cy + s * local[0] + c * local[1],
            M.FLOOR_Z + M.SHELF_BOARD_HEIGHTS[0] + M.CAN_HALF_HEIGHT,
        )
        d.qpos[self._can_qpos + 3 : self._can_qpos + 7] = (1, 0, 0, 0)
        d.qvel[:] = 0.0
        self._settle()
        info.update(shelf_pose=self.shelf_pose.copy(), table_pose=self.goal.copy())
        return self._obs(), info

    def is_success(self) -> bool:
        can = self.can_pos
        on_target = np.linalg.norm(can[:2] - self.target_pos[:2]) < SUCCESS_RADIUS + 0.01
        resting = abs(can[2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)) < 0.01
        upright = self.data.xmat[self._can_body].reshape(3, 3)[2, 2] > 0.95
        return bool(on_target and resting and upright and not self._can_touches_hand())


def _clearance(point, rects) -> float:
    """Distance from a point to the nearest axis-aligned rectangle (cx, cy, hx, hy)."""
    best = math.inf
    for cx, cy, hx, hy in rects:
        dx = max(abs(point[0] - cx) - hx, 0.0)
        dy = max(abs(point[1] - cy) - hy, 0.0)
        best = min(best, math.hypot(dx, dy))
    return best


def _rect_gap(a, b) -> float:
    dx = max(abs(a[0] - b[0]) - a[2] - b[2], 0.0)
    dy = max(abs(a[1] - b[1]) - a[3] - b[3], 0.0)
    return math.hypot(dx, dy)


TASKS = {"pick_place": H2DPickPlaceEnv, "navigate": H2DNavigateEnv, "fetch": H2DFetchEnv}


def make_env(task: str, **kwargs) -> H2DEnv:
    try:
        return TASKS[task](**kwargs)
    except KeyError:
        raise ValueError(f"unknown task {task!r}, expected one of {list(TASKS)}") from None
