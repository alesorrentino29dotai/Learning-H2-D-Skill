"""Response of the wheeled base to velocity commands: dead time, acceleration limits, lag.

The parameters are those Unitree identified on a real G1-D (unitreerobotics/unitree_sim_isaaclab,
robots/sysid/g1d.py, 2026-11-13). G1-D is Unitree's other wheeled humanoid; no identification
of the H2-D base is published, so these are a stand-in, not H2-D data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxisResponse:
    delay: float  # s of dead time
    gain: float
    accel: float  # max |dv/dt| while speeding up
    decel: float  # max |dv/dt| while slowing down
    tau: float  # s, first-order lag after the rate limit


G1D_LINEAR = AxisResponse(delay=0.14, gain=1.0, accel=0.35, decel=1.2, tau=0.02)
G1D_ANGULAR = AxisResponse(delay=0.10, gain=0.97, accel=1.8, decel=4.0, tau=0.02)


class _Axis:
    def __init__(self, response: AxisResponse, dt: float):
        self.r, self.dt = response, dt
        self.queue: deque[float] = deque([0.0] * max(1, round(response.delay / dt)))
        self.limited = 0.0
        self.out = 0.0

    def step(self, command: float) -> float:
        self.queue.append(command)
        delayed = self.r.gain * self.queue.popleft()
        speeding_up = abs(delayed) > abs(self.limited) and np.sign(delayed) == np.sign(self.limited or delayed)
        rate = (self.r.accel if speeding_up else self.r.decel) * self.dt
        self.limited += float(np.clip(delayed - self.limited, -rate, rate))
        alpha = self.dt / (self.r.tau + self.dt)
        self.out += alpha * (self.limited - self.out)
        return self.out


class BaseResponse:
    """Turns commanded (forward speed, turn rate) into what the base actually tracks."""

    def __init__(self, dt: float, linear: AxisResponse = G1D_LINEAR, angular: AxisResponse = G1D_ANGULAR):
        self.dt, self.linear_cfg, self.angular_cfg = dt, linear, angular
        self.reset()

    def reset(self) -> None:
        self._linear = _Axis(self.linear_cfg, self.dt)
        self._angular = _Axis(self.angular_cfg, self.dt)

    def step(self, forward: float, turn: float) -> tuple[float, float]:
        return self._linear.step(forward), self._angular.step(turn)
