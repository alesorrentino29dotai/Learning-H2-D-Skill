"""Scripted pick-and-place expert: Cartesian waypoints tracked with inverse kinematics.

It reads the can and target positions from the simulator (privileged information), so it
is only a source of demonstrations, not a policy that could run on the real robot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import H2DEnv, H2DNavigateEnv, H2DPickPlaceEnv
from h2d_skill.sim.ik import ArmIK

GRASP_DZ = 0.01  # grasp point above the can centre
STANDOFF = 0.09  # the palm faces inward, so the hand approaches the can sideways (along y)
LIFT = 0.08


@dataclass
class _Segment:
    pos: np.ndarray
    closure: float  # 0 = open hand, 1 = closed hand
    steps: int


class ScriptedExpert:
    def __init__(self, env: H2DPickPlaceEnv, rng: np.random.Generator | None = None, jitter: float = 0.0):
        """`jitter` (m) perturbs the intermediate waypoints so that demonstrations are not identical."""
        self.env = env
        self.rng = rng or np.random.default_rng()
        self.jitter = jitter
        self._ik = {side: ArmIK(env.model, side) for side in C.SIDES}

    def reset(self) -> None:
        env = self.env
        self.side = env.side
        self._open = np.array(C.HAND_OPEN[self.side])
        self._closed = np.array(C.HAND_CLOSED[self.side])
        ik = self._ik[self.side]
        ik.sync(env.data.qpos)
        start, self._quat = ik.pose()
        can, target = env.can_pos, env.target_pos
        grasp = can + (0.0, 0.0, GRASP_DZ)
        place = np.array([target[0], target[1], grasp[2] + 0.004])
        outward = np.array([0.0, STANDOFF if self.side == "left" else -STANDOFF, 0.0])
        up = np.array([0.0, 0.0, LIFT])
        over = grasp + outward
        over[2] = start[2] + 0.03

        def noisy(p):
            return p + self.rng.uniform(-self.jitter, self.jitter, 3)

        speed = 1.0 + (self.rng.uniform(-0.15, 0.15) if self.jitter else 0.0)
        plan = [
            (noisy(over), 0.0, 30),  # travel above the can: it may stand between home and pre-grasp
            (noisy(grasp + outward), 0.0, 25),
            (grasp, 0.0, 25),
            (grasp, 1.0, 15),
            (noisy(grasp + up), 1.0, 20),
            (noisy(place + up), 1.0, 40),
            (place, 1.0, 22),
            (place, 0.0, 15),
            (noisy(place + outward), 0.0, 22),
            (start, 0.0, 30),
        ]
        self._segments = [_Segment(np.asarray(p, float), c, max(2, round(n * speed))) for p, c, n in plan]
        self._from_pos, self._from_closure = start, 0.0
        self._seg, self._t = 0, 0

    @property
    def done(self) -> bool:
        return self._seg >= len(self._segments)

    def act(self) -> np.ndarray:
        action = self.env.home_action()
        if self.done:
            return action
        seg = self._segments[self._seg]
        self._t += 1
        s = self._t / seg.steps
        s = s * s * (3.0 - 2.0 * s)  # smoothstep
        pos = (1 - s) * self._from_pos + s * seg.pos
        closure = (1 - s) * self._from_closure + s * seg.closure
        action[C.ARM_SLICE[self.side]], _ = self._ik[self.side].solve(pos, self._quat, iters=10)
        action[C.HAND_SLICE[self.side]] = (1 - closure) * self._open + closure * self._closed
        if self._t >= seg.steps:
            self._from_pos, self._from_closure = seg.pos, seg.closure
            self._seg, self._t = self._seg + 1, 0
        return action


def make_expert(env: H2DEnv, rng: np.random.Generator | None = None, jitter: float = 0.0):
    """Scripted expert for the task of `env`; `jitter` adds variation between demonstrations."""
    if type(env).__name__ == "H2DFetchEnv":
        raise TypeError("the fetch task has no scripted expert yet: drive it with an agent or by teleoperation")
    if isinstance(env, H2DNavigateEnv):
        from h2d_skill.training.navigation import NavigationExpert

        return NavigationExpert(env, rng, jitter=jitter)
    if isinstance(env, H2DPickPlaceEnv):
        return ScriptedExpert(env, rng, jitter=0.01 * jitter)
    raise TypeError(f"no expert for {type(env).__name__}")
