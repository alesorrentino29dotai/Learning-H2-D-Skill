import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import H2DPickPlaceEnv
from h2d_skill.training.experts import ScriptedExpert


@pytest.fixture(scope="module")
def env():
    env = H2DPickPlaceEnv(image_size=(96, 128))
    yield env
    env.close()


def run_expert(env, seed, side):
    obs, _ = env.reset(seed=seed, options={"side": side})
    expert = ScriptedExpert(env)
    expert.reset()
    while not expert.done:
        obs, _, terminated, _, _ = env.step(expert.act())
        if terminated:
            return True, obs
    return False, obs


def test_layout(env):
    obs, info = env.reset(seed=0)
    # 28 arm and hand servos, 4 held joints, 3 base and 2 wheel velocity servos
    assert env.model.nu == len(C.JOINT_NAMES) + len(C.HELD_JOINTS) + 3 + 2 == 37
    assert obs["agent_pos"].shape == (30,) and obs["agent_pos"].dtype == np.float32
    assert set(obs["pixels"]) == set(C.CAMERAS)
    assert obs["pixels"]["head"].shape == (96, 128, 3)
    assert env.action_space.contains(env.home_action())
    assert not info["is_success"]


def test_home_pose_is_held(env):
    obs, _ = env.reset(seed=1)
    for _ in range(30):
        obs, reward, terminated, _, _ = env.step(env.home_action())
    error = np.abs(obs["agent_pos"] - env.home_action())
    assert error[28:].max() < 0.01  # base still
    assert error[:14].max() < 0.03  # arms (PD with Unitree gains and joint friction)
    # Hands: joint friction loss (0.2 Nm) over kp (1.5) leaves a dead band of about 0.13 rad.
    assert error[14:28].max() < 0.15
    assert reward == 0.0 and not terminated


def test_reset_is_deterministic(env):
    a, _ = env.reset(seed=7)
    can_a = env.can_pos
    b, _ = env.reset(seed=7)
    np.testing.assert_allclose(a["agent_pos"], b["agent_pos"])
    np.testing.assert_allclose(can_a, env.can_pos)


@pytest.mark.parametrize("side", C.SIDES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scripted_expert_succeeds(env, side, seed):
    success, _ = run_expert(env, seed, side)
    assert success
