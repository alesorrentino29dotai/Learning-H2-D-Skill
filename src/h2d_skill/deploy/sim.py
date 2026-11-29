"""Deployment simulation: the training physics seen through an imperfect robot.

Same scenes and tasks as the training environments, but the policy gets observations that
are late and noisy, its actions reach the actuators late, and the physics can differ from
the one it was trained on (see `perturbations`). It needs no ROS, so the V&V suite can run
it anywhere; the ROS 2 bridge in `ros/` exposes the same simulation over topics.

Not modelled yet: asynchronous inference of action chunks (a slow policy is approximated
here by action latency), and dropped or reordered messages.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from h2d_skill.deploy.contract import Observation
from h2d_skill.deploy.perturbations import NOMINAL, Perturbation
from h2d_skill.training.envs import H2DEnv


class DeploySim:
    def __init__(self, env: H2DEnv, perturbation: Perturbation = NOMINAL, seed: int = 0):
        self.env = env
        self.perturbation = perturbation
        self.rng = np.random.default_rng(seed)
        perturbation.apply(env, self.rng)
        self._observations: deque[Observation] = deque()
        self._actions: deque[np.ndarray] = deque()

    def _measure(self, obs: dict) -> Observation:
        p = self.perturbation
        state = obs["agent_pos"]
        images = obs["pixels"]
        if p.state_noise:
            state = (state + self.rng.normal(0.0, p.state_noise, state.shape)).astype(np.float32)
        if p.image_noise:
            images = {
                cam: np.clip(img + self.rng.normal(0.0, p.image_noise, img.shape), 0, 255).astype(np.uint8)
                for cam, img in images.items()
            }
        return Observation(stamp=float(self.env.data.time), state=state, images=images)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[Observation, dict]:
        obs, info = self.env.reset(seed=seed, options=options)
        first = self._measure(obs)
        p = self.perturbation
        self._observations = deque([first] * (p.observation_latency + 1), maxlen=p.observation_latency + 1)
        self._actions = deque([self.env.home_action()] * p.action_latency)
        return first, info

    def step(self, action: np.ndarray) -> tuple[Observation, bool, bool, dict]:
        """Sends one command, advances one control period; returns what the policy sees next."""
        self._actions.append(np.asarray(action, dtype=np.float32))
        obs, _, terminated, truncated, info = self.env.step(self._actions.popleft())
        self._observations.append(self._measure(obs))
        return self._observations[0], terminated, truncated, info
