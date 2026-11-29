"""Teleoperation logic, independent of any viewer: drag a target per hand, toggle the hands.

Each control period the arm joints come from inverse kinematics toward the target pose
(the same IK as the scripted expert), and each hand moves between its open and closed
posture. The physics is the one the policy is trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from h2d_skill import constants as C
from h2d_skill.env import H2DPickPlaceEnv
from h2d_skill.ik import ArmIK

HAND_TRAVEL_TIME = 0.5  # s to go from open to closed


@dataclass
class SideStatus:
    closure: float  # 0 open .. 1 closed (commanded)
    ik_error: float  # m between target and reachable grasp point
    hand_error: float  # max |commanded - measured| over the hand joints, rad


class TeleopController:
    def __init__(self, env: H2DPickPlaceEnv):
        if env.model.nmocap < 3:
            raise ValueError("the environment needs teleop_targets=True")
        self.env = env
        m = env.model
        self._mocap = {side: m.body(f"{side}_target").mocapid[0] for side in C.SIDES}
        self._ik = {side: ArmIK(m, side) for side in C.SIDES}
        self._step = 1.0 / (HAND_TRAVEL_TIME * C.FPS)
        self.closure = {side: 0.0 for side in C.SIDES}
        self.closing = {side: False for side in C.SIDES}
        self.action = env.home_action()
        self.ik_error = {side: 0.0 for side in C.SIDES}

    def reset(self, seed: int | None = None, side: str | None = None) -> dict:
        _, info = self.env.reset(seed=seed, options={"side": side})
        self.closure = {s: 0.0 for s in C.SIDES}
        self.closing = {s: False for s in C.SIDES}
        self.action = self.env.home_action()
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
        self.closing[side] = not self.closing[side]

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
            goal = 1.0 if self.closing[side] else 0.0
            self.closure[side] += float(np.clip(goal - self.closure[side], -self._step, self._step))
            c = self.closure[side]
            action[C.HAND_SLICE[side]] = (1 - c) * np.array(C.HAND_OPEN[side]) + c * np.array(C.HAND_CLOSED[side])
        return self.env.simulate(action)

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
