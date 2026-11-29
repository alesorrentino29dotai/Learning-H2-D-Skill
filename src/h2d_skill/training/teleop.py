"""Teleoperation logic, independent of any viewer: drag a target per hand, toggle the hands.

Each control period the arm joints come from inverse kinematics toward the target pose
(the same IK as the scripted expert), and each hand moves between its open and closed
posture. The physics is the one the policy is trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import H2DEnv
from h2d_skill.sim.ik import ArmIK

HAND_TRAVEL_TIME = 0.5  # s to go from open to closed
MOVE_STEP = 0.01  # m per key press
HAND_STEP = 0.25  # closure per key press
ROLL_STEP = 0.1745  # rad (10 degrees) per key press
SPEED_STEP = 0.1  # m/s per key press, base mode
TURN_STEP = 0.2  # rad/s per key press, base mode

# GLFW key codes, as passed to the viewer's key callback.
KEY_SPACE, KEY_INSERT, KEY_DELETE = 32, 260, 261
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269
KEY_F8, KEY_F9, KEY_F10 = 297, 298, 299

KEY_HELP = (
    "ARM: arrows: target forward/back/left/right   PgUp/PgDn: up/down   Home/End: close/open hand\n"
    "     F9/F10: roll wrist   F8: targets on hands\n"
    "BASE: up/down: faster/slower   left/right: turn   Home or End: stop\n"
    "Insert: left arm > right arm > base   Delete: new scene   Space: pause"
)
MODES = ("left", "right", "base")


@dataclass
class SideStatus:
    closure: float  # 0 open .. 1 closed (commanded)
    ik_error: float  # m between target and reachable grasp point
    hand_error: float  # max |commanded - measured| over the hand joints, rad


class TeleopController:
    def __init__(self, env: H2DEnv):
        if env.model.nmocap < 3:
            raise ValueError("the environment needs teleop_targets=True")
        self.env = env
        m = env.model
        self._mocap = {side: m.body(f"{side}_target").mocapid[0] for side in C.SIDES}
        self._ik = {side: ArmIK(m, side) for side in C.SIDES}
        self._step = 1.0 / (HAND_TRAVEL_TIME * C.FPS)
        self.closure = {side: 0.0 for side in C.SIDES}
        self.closure_goal = {side: 0.0 for side in C.SIDES}
        self.action = env.home_action()
        self.ik_error = {side: 0.0 for side in C.SIDES}
        self.base_command = np.zeros(2)  # forward speed, turn rate

    def reset(self, seed: int | None = None, side: str | None = None) -> dict:
        _, info = self.env.reset(seed=seed, options={"side": side})
        self.closure = {s: 0.0 for s in C.SIDES}
        self.closure_goal = {s: 0.0 for s in C.SIDES}
        self.action = self.env.home_action()
        self.base_command = np.zeros(2)
        self.targets_home()
        return info

    def targets_home(self) -> None:
        """Puts each target on the current grasp point of its hand."""
        d = self.env.data
        for side in C.SIDES:
            ik = self._ik[side]
            ik.sync(d.qpos)
            pos, quat = ik.pose()
            d.mocap_pos[self._mocap[side]] = pos
            d.mocap_quat[self._mocap[side]] = quat

    def toggle_hand(self, side: str) -> None:
        self.closure_goal[side] = 0.0 if self.closure_goal[side] > 0.5 else 1.0

    def adjust_hand(self, side: str, delta: float) -> None:
        """Moves the hand closure goal by `delta` (0 open .. 1 closed)."""
        self.closure_goal[side] = float(np.clip(self.closure_goal[side] + delta, 0.0, 1.0))

    def move_target(self, side: str, delta) -> None:
        """Moves a target by `delta` metres in the robot frame (x forward, y left, z up)."""
        pos, _ = self.target(side)
        self.set_target(side, pos + np.asarray(delta, dtype=float))

    def target(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        d = self.env.data
        return d.mocap_pos[self._mocap[side]].copy(), d.mocap_quat[self._mocap[side]].copy()

    def set_target(self, side: str, pos, quat=None) -> None:
        d = self.env.data
        d.mocap_pos[self._mocap[side]] = pos
        if quat is not None:
            d.mocap_quat[self._mocap[side]] = quat

    def tick(self) -> bool:
        """One control period (1/FPS s); returns task success."""
        action = self.action
        for side in C.SIDES:
            pos, quat = self.target(side)
            q, err = self._ik[side].solve(pos, quat, iters=10)
            action[C.ARM_SLICE[side]] = q
            self.ik_error[side] = err
            goal = self.closure_goal[side]
            self.closure[side] += float(np.clip(goal - self.closure[side], -self._step, self._step))
            c = self.closure[side]
            action[C.HAND_SLICE[side]] = (1 - c) * np.array(C.HAND_OPEN[side]) + c * np.array(C.HAND_CLOSED[side])
        action[C.BASE_SLICE] = self.base_command
        before = self.env.base_pose()
        success = self.env.simulate(action)
        self._carry_targets(before, self.env.base_pose())
        return success

    def set_base_command(self, forward: float, turn: float) -> None:
        self.base_command = np.array([
            np.clip(forward, -C.BASE_MAX_SPEED, C.BASE_MAX_SPEED), np.clip(turn, -C.BASE_MAX_TURN, C.BASE_MAX_TURN)
        ])

    def _carry_targets(self, before, after) -> None:
        """Moves the hand targets with the base, so that the arms keep their pose on the robot."""
        turn = after[2] - before[2]
        if np.allclose(before, after, atol=1e-6):
            return
        c0, s0 = np.cos(before[2]), np.sin(before[2])
        c1, s1 = np.cos(after[2]), np.sin(after[2])
        rot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(rot, np.array([0.0, 0.0, 1.0]), turn)
        for side in C.SIDES:
            pos, quat = self.target(side)
            dx, dy = pos[0] - before[0], pos[1] - before[1]
            lx, ly = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
            new_quat = np.zeros(4)
            mujoco.mju_mulQuat(new_quat, rot, quat)
            self.set_target(side, [after[0] + c1 * lx - s1 * ly, after[1] + s1 * lx + c1 * ly, pos[2]], new_quat)

    def status(self, side: str) -> SideStatus:
        measured = self.env.state()[C.HAND_SLICE[side]]
        return SideStatus(
            closure=self.closure[side],
            ik_error=self.ik_error[side],
            hand_error=float(np.abs(measured - self.action[C.HAND_SLICE[side]]).max()),
        )

    def rotate_target(self, side: str, axis: str, angle: float) -> None:
        """Rotates a target about its own x, y or z axis."""
        _, quat = self.target(side)
        delta = np.zeros(4)
        vec = {"x": [1.0, 0, 0], "y": [0, 1.0, 0], "z": [0, 0, 1.0]}[axis]
        mujoco.mju_axisAngle2Quat(delta, np.array(vec), angle)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, quat, delta)
        self.set_target(side, self.target(side)[0], out)


class KeyboardCommands:
    """Maps viewer key presses to teleoperation commands. Insert cycles left arm, right arm, base."""

    def __init__(self, teleop: TeleopController, seed: int = 0):
        self.teleop = teleop
        self.mode = "left"
        self.seed = seed
        self.paused = False

    @property
    def side(self) -> str:
        """Arm that the arm keys act on (the last arm selected, also in base mode)."""
        return self._side if self.mode == "base" else self.mode

    _side = "left"

    def handle(self, key: int) -> None:
        t = self.teleop
        if key == KEY_INSERT:
            if self.mode != "base":
                self._side = self.mode
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        elif key == KEY_DELETE:
            self.seed += 1
            t.reset(seed=self.seed)
        elif key == KEY_SPACE:
            self.paused = not self.paused
        elif self.mode == "base":
            forward, turn = t.base_command
            if key in (KEY_UP, KEY_DOWN):
                t.set_base_command(forward + (SPEED_STEP if key == KEY_UP else -SPEED_STEP), turn)
            elif key in (KEY_LEFT, KEY_RIGHT):
                t.set_base_command(forward, turn + (TURN_STEP if key == KEY_LEFT else -TURN_STEP))
            elif key in (KEY_HOME, KEY_END):
                t.set_base_command(0.0, 0.0)
        else:
            self._arm_key(key)

    def _arm_key(self, key: int) -> None:
        t, side = self.teleop, self.mode
        moves = {
            KEY_UP: (MOVE_STEP, 0, 0), KEY_DOWN: (-MOVE_STEP, 0, 0),
            KEY_LEFT: (0, MOVE_STEP, 0), KEY_RIGHT: (0, -MOVE_STEP, 0),
            KEY_PAGE_UP: (0, 0, MOVE_STEP), KEY_PAGE_DOWN: (0, 0, -MOVE_STEP),
        }
        if key in moves:
            # Arrow directions are in the robot frame, whatever the base heading.
            yaw = t.env.base_pose()[2]
            dx, dy, dz = moves[key]
            t.move_target(side, (np.cos(yaw) * dx - np.sin(yaw) * dy, np.sin(yaw) * dx + np.cos(yaw) * dy, dz))
        elif key == KEY_HOME:
            t.adjust_hand(side, HAND_STEP)
        elif key == KEY_END:
            t.adjust_hand(side, -HAND_STEP)
        elif key in (KEY_F9, KEY_F10):
            t.rotate_target(side, "x", ROLL_STEP if key == KEY_F9 else -ROLL_STEP)
        elif key == KEY_F8:
            t.targets_home()
