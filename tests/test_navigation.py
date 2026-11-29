import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from h2d_skill.sim import constants as C
from h2d_skill.sim.base import BaseResponse
from h2d_skill.training.envs import H2DNavigateEnv
from h2d_skill.training.navigation import NavigationExpert


@pytest.fixture(scope="module")
def env():
    env = H2DNavigateEnv(image_size=(48, 64))
    yield env
    env.close()


def test_base_response_follows_g1d_identification():
    base = BaseResponse(1.0 / C.FPS)
    speeds = [base.step(0.6, 0.0)[0] for _ in range(2 * C.FPS)]
    assert speeds[3] == 0.0  # 0.14 s dead time
    assert speeds[C.FPS] == pytest.approx(0.30, abs=0.03)  # 0.35 m/s^2 after the delay
    assert speeds[-1] == pytest.approx(0.6, abs=0.01)


def test_base_drives_forward_in_robot_frame(env):
    env.reset(seed=0)
    start = env.base_pose()
    action = env.home_action()
    action[C.BASE_SLICE] = (0.4, 0.0)
    for _ in range(2 * C.FPS):
        env.simulate(action)
    pose = env.base_pose()
    moved = pose[:2] - start[:2]
    assert np.linalg.norm(moved) > 0.3
    heading = math.atan2(moved[1], moved[0])
    assert abs((heading - start[2] + math.pi) % (2 * math.pi) - math.pi) < 0.05
    assert env.base_velocity()[0] == pytest.approx(0.4, abs=0.03)


def test_layout_is_reproducible(env):
    _, a = env.reset(seed=5)
    obstacles = list(env.obstacles)
    _, b = env.reset(seed=5)
    np.testing.assert_allclose(a["goal"], b["goal"])
    assert obstacles == env.obstacles


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_navigation_expert_reaches_the_table_without_collisions(env, seed):
    env.reset(seed=seed)
    expert = NavigationExpert(env)
    expert.reset()
    success = False
    for _ in range(env.max_episode_steps):
        _, _, terminated, _, info = env.step(expert.act())
        assert info["collisions"] == 0
        if terminated:
            success = True
            break
    assert success
