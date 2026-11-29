import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from h2d_skill.sim import model as M
from h2d_skill.sim.ik import ArmIK
from h2d_skill.training.envs import make_env


@pytest.fixture(scope="module")
def env():
    env = make_env("fetch", image_size=(48, 64))
    yield env
    env.close()


def test_can_starts_on_the_low_shelf_board(env):
    _, info = env.reset(seed=0)
    assert env.can_pos[2] == pytest.approx(M.FLOOR_Z + M.SHELF_BOARD_HEIGHTS[0] + M.CAN_HALF_HEIGHT, abs=0.005)
    assert not env.is_success()
    assert {"shelf_pose", "table_pose"} <= set(info)


def test_the_shelf_needs_the_lift(env):
    env.reset(seed=0)
    env._place_robot(*env.shelf_pose)
    lift = env._held_qpos[env._held_names.index("waist_heave_joint")]

    def best_reach(height):
        env.data.qpos[lift] = height
        mujoco.mj_forward(env.model, env.data)
        errors = []
        for side in ("left", "right"):
            ik = ArmIK(env.model, side)
            ik.sync(env.data.qpos)
            errors.append(ik.solve(env.can_pos + (0, 0, 0.01), ik.pose()[1], iters=300)[1])
        return min(errors)

    assert best_reach(0.0) > 0.3  # column up: the can is far out of reach
    assert best_reach(-0.45) < 0.01  # column down: reachable


def test_held_joint_follows_its_target(env):
    env.reset(seed=1)
    env.set_held_joint("waist_heave_joint", -0.2)
    for _ in range(90):
        env.simulate(env.home_action())
    assert env.held_joint("waist_heave_joint") == pytest.approx(-0.2, abs=0.02)
    env.reset(seed=1)
    assert env.held_joint("waist_heave_joint") == pytest.approx(0.0, abs=0.02)  # reset restores the default
