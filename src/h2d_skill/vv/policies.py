"""Policies under test, behind one interface: reset(env), act(observation) -> action."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from h2d_skill.deploy.contract import Observation
from h2d_skill.sim import constants as C
from h2d_skill.training.envs import H2DEnv


class Policy(Protocol):
    name: str

    def reset(self, env: H2DEnv) -> None: ...
    def act(self, observation: Observation) -> np.ndarray: ...
    def finished(self) -> bool: ...
    def identity(self) -> dict: ...


class ExpertPolicy:
    """The scripted experts. They read the true simulator state, so they ignore sensor noise
    and observation latency: a reference for what the task and the physics allow, and a
    check of the deployment simulation itself. Not a deployable policy."""

    name = "expert"

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)
        self._expert = None

    def reset(self, env: H2DEnv) -> None:
        from h2d_skill.training.experts import make_expert

        self._expert = make_expert(env, self._rng, jitter=0.0)
        self._expert.reset()

    def act(self, observation: Observation) -> np.ndarray:
        return self._expert.act()

    def finished(self) -> bool:
        return self._expert.done

    def identity(self) -> dict:
        return {"type": "scripted expert", "privileged": True}


class LeRobotPolicy:
    """A LeRobot checkpoint (pi0.5, ACT, ...), run on the observations of the contract."""

    def __init__(self, path: str, device: str | None = None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self._torch = torch
        self.path = path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        config = PreTrainedConfig.from_pretrained(path)
        config.device = str(self.device)
        self.name = f"{config.type}:{Path(path).parent.parent.name or Path(path).name}"
        self._type = config.type
        self._policy = get_policy_class(config.type).from_pretrained(path, config=config).to(self.device).eval()
        self._pre, self._post = make_pre_post_processors(config, pretrained_path=path)
        self._task = ""

    def reset(self, env: H2DEnv) -> None:
        self._policy.reset()
        self._task = env.task

    def act(self, observation: Observation) -> np.ndarray:
        torch = self._torch
        batch = {"observation.state": torch.from_numpy(observation.state).unsqueeze(0).to(self.device),
                 "task": [self._task]}
        for cam in C.CAMERAS:
            image = torch.from_numpy(observation.images[cam]).permute(2, 0, 1).float() / 255.0
            batch[f"observation.images.{cam}"] = image.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            action = self._post(self._policy.select_action(self._pre(batch)))
        return action.squeeze(0).float().cpu().numpy()

    def finished(self) -> bool:
        return False

    def identity(self) -> dict:
        weights = Path(self.path) / "model.safetensors"
        digest = None
        if weights.is_file():
            h = hashlib.sha256()
            with weights.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            digest = h.hexdigest()
        return {"type": self._type, "path": str(self.path), "weights_sha256": digest, "privileged": False}


def make_policy(spec: str, device: str | None = None) -> Policy:
    """`expert`, or the path (or Hub id) of a LeRobot checkpoint."""
    return ExpertPolicy() if spec == "expert" else LeRobotPolicy(spec, device)
