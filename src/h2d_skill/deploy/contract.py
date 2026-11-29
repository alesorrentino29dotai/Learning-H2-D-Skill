"""The robot contract: what a policy sees and commands, whoever is on the other side.

The training environments, the deployment simulation, the ROS 2 bridge and, later, the real
robot all meet here. Anything that changes this file changes the interface of the policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.sim.sensors import FRAMES, TOPICS  # ROS names of navigation sensors and frames

CONTROL_RATE = C.FPS  # Hz, one action per control period
COMMAND_TIMEOUT = 0.3  # s without a command before the base stops (as on Unitree's wheeled bases)
STATE_NAMES = C.STATE_NAMES  # 30 entries: 28 joint positions (rad), base speed (m/s), turn rate (rad/s)
ACTION_NAMES = C.STATE_NAMES  # same layout: joint position targets, base velocity commands
CAMERAS = C.CAMERAS
IMAGE_SIZE = (240, 320)  # height, width of the policy cameras

__all__ = [
    "ACTION_NAMES", "CAMERAS", "COMMAND_TIMEOUT", "CONTROL_RATE", "FRAMES", "IMAGE_SIZE",
    "Observation", "STATE_NAMES", "TOPICS",
]


@dataclass
class Observation:
    """One policy observation. `stamp` is the simulation time it was measured at (s)."""

    stamp: float
    state: np.ndarray  # (30,) float32
    images: dict[str, np.ndarray]  # camera -> (H, W, 3) uint8

    def as_gym(self) -> dict:
        return {"agent_pos": self.state, "pixels": self.images}
