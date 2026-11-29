"""Scripted navigation expert: A* on an occupancy grid, pure pursuit, then a straight approach.

Like the pick-and-place expert, it reads the map and the goal from the simulator
(privileged information): it is a source of demonstrations, not a navigation stack.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import ROBOT_RADIUS, ROOM_X, ROOM_Y, H2DNavigateEnv, _clearance, wrap_angle

GRID = 0.05  # m per cell
PLAN_RADIUS = ROBOT_RADIUS + 0.05  # inflation of obstacles and walls
PREGOAL_BACK = 0.7  # m behind the goal, where the straight approach starts
LOOKAHEAD = 0.5  # m
MAX_SPEED = 0.6  # m/s
MAX_TURN = 1.0  # rad/s
APPROACH_SPEED = 0.25  # m/s


class OccupancyGrid:
    def __init__(self, rects):
        self.x0, self.y0 = ROOM_X[0], ROOM_Y[0]
        self.nx = int(round((ROOM_X[1] - ROOM_X[0]) / GRID))
        self.ny = int(round((ROOM_Y[1] - ROOM_Y[0]) / GRID))
        free = np.zeros((self.nx, self.ny), dtype=bool)
        for i in range(self.nx):
            for j in range(self.ny):
                x, y = self.center(i, j)
                wall = min(x - ROOM_X[0], ROOM_X[1] - x, y - ROOM_Y[0], ROOM_Y[1] - y)
                free[i, j] = wall > PLAN_RADIUS and _clearance((x, y), rects) > PLAN_RADIUS
        self.free = free

    def center(self, i: int, j: int) -> tuple[float, float]:
        return self.x0 + (i + 0.5) * GRID, self.y0 + (j + 0.5) * GRID

    def cell(self, x: float, y: float) -> tuple[int, int]:
        i = min(max(int((x - self.x0) / GRID), 0), self.nx - 1)
        j = min(max(int((y - self.y0) / GRID), 0), self.ny - 1)
        return i, j

    def nearest_free(self, cell):
        if self.free[cell]:
            return cell
        idx = np.argwhere(self.free)
        k = np.argmin(((idx - np.array(cell)) ** 2).sum(axis=1))
        return tuple(idx[k])

    def astar(self, start_xy, goal_xy) -> list[np.ndarray] | None:
        start = self.nearest_free(self.cell(*start_xy))
        goal = self.nearest_free(self.cell(*goal_xy))
        moves = [(di, dj, math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]

        def h(c):
            dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
            return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

        frontier = [(h(start), 0.0, start)]
        came, cost = {start: None}, {start: 0.0}
        while frontier:
            _, g, cur = heapq.heappop(frontier)
            if cur == goal:
                break
            if g > cost[cur]:
                continue
            for di, dj, step in moves:
                nxt = (cur[0] + di, cur[1] + dj)
                if not (0 <= nxt[0] < self.nx and 0 <= nxt[1] < self.ny) or not self.free[nxt]:
                    continue
                ng = g + step
                if ng < cost.get(nxt, math.inf):
                    cost[nxt], came[nxt] = ng, cur
                    heapq.heappush(frontier, (ng + h(nxt), ng, nxt))
        if goal not in came:
            return None
        cells, c = [], goal
        while c is not None:
            cells.append(c)
            c = came[c]
        cells.reverse()
        return self._shortcut([np.array(self.center(*c)) for c in cells])

    def _line_free(self, a, b) -> bool:
        n = max(2, int(np.linalg.norm(b - a) / (GRID / 2)))
        return all(self.free[self.cell(*(a + (b - a) * t))] for t in np.linspace(0, 1, n))

    def _shortcut(self, points):
        out, i = [points[0]], 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self._line_free(points[i], points[j]):
                j -= 1
            out.append(points[j])
            i = j
        return out


def _densify(points, step=0.05):
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out.extend(a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:])
    return np.array(out)


class NavigationExpert:
    def __init__(self, env: H2DNavigateEnv, rng: np.random.Generator | None = None, jitter: float = 0.0):
        """`jitter` scales random variations of speed and lookahead between demonstrations."""
        self.env = env
        self.rng = rng or np.random.default_rng()
        self.jitter = jitter

    def reset(self) -> None:
        env = self.env
        goal = env.goal
        direction = np.array([math.cos(goal[2]), math.sin(goal[2])])
        self.pregoal = goal[:2] - PREGOAL_BACK * direction
        grid = OccupancyGrid([*env.obstacles, env.table_rect])
        path = grid.astar(env.base_pose()[:2], self.pregoal)
        if path is None:
            raise RuntimeError("no path to the table")
        path[0] = env.base_pose()[:2]
        path[-1] = self.pregoal
        self.path = _densify(path)
        self.max_speed = MAX_SPEED * (1 + self.jitter * self.rng.uniform(-0.3, 0.2))
        self.lookahead = LOOKAHEAD * (1 + self.jitter * self.rng.uniform(-0.2, 0.2))
        self.phase, self._stop_ticks = "follow", 0

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def _follow(self, pose) -> tuple[float, float]:
        d = np.linalg.norm(self.path - pose[:2], axis=1)
        k = int(np.argmin(d))
        ahead = np.cumsum(np.r_[0, np.linalg.norm(np.diff(self.path[k:], axis=0), axis=1)])
        idx = k + int(np.searchsorted(ahead, self.lookahead))
        point = self.path[min(idx, len(self.path) - 1)]
        to_end = float(np.linalg.norm(self.path[-1] - pose[:2]))
        alpha = wrap_angle(math.atan2(point[1] - pose[1], point[0] - pose[0]) - pose[2])
        if to_end < 0.08:
            self.phase = "align"
            return 0.0, 0.0
        if abs(alpha) > 0.6:
            return 0.0, float(np.clip(1.5 * alpha, -MAX_TURN, MAX_TURN))
        v = self.max_speed * math.cos(alpha) * min(1.0, to_end / 0.8)
        return max(v, 0.08), float(np.clip(2.0 * alpha, -MAX_TURN, MAX_TURN))

    def act(self) -> np.ndarray:
        env = self.env
        action = env.home_action()
        pose = env.base_pose()
        goal = env.goal
        v = w = 0.0
        if self.phase == "follow":
            v, w = self._follow(pose)
        if self.phase == "align":
            err = wrap_angle(goal[2] - pose[2])
            w = float(np.clip(2.0 * err, -MAX_TURN, MAX_TURN))
            if abs(err) < 0.03 and abs(env.base_velocity()[1]) < 0.05:
                self.phase, w = "approach", 0.0
        if self.phase == "approach":
            direction = np.array([math.cos(goal[2]), math.sin(goal[2])])
            offset = goal[:2] - pose[:2]
            along = float(offset @ direction)
            lateral = float(offset @ np.array([-direction[1], direction[0]]))
            v = float(np.clip(1.0 * along, 0.0, APPROACH_SPEED))
            w = float(np.clip(2.0 * wrap_angle(goal[2] - pose[2]) + 3.0 * lateral * np.sign(v), -0.5, 0.5))
            if along < 0.01:
                self.phase, v, w = "stop", 0.0, 0.0
        if self.phase == "stop":
            v = w = 0.0
            self._stop_ticks += 1
            if self._stop_ticks >= C.FPS:
                self.phase = "done"
        action[C.BASE_SLICE] = (v, w)
        return action
