import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.training.envs import H2DPickPlaceEnv
from h2d_skill.training.teleop import TeleopController


@pytest.fixture(scope="module")
def teleop():
    env = H2DPickPlaceEnv(image_size=(96, 128), teleop_targets=True)
    yield TeleopController(env)
    env.close()


def move(teleop, side, pos, ticks):
    start, _ = teleop.target(side)
    for i in range(1, ticks + 1):
        teleop.set_target(side, start + (np.asarray(pos) - start) * i / ticks)
        teleop.tick()


@pytest.mark.parametrize("side", C.SIDES)
def test_scripted_teleop_picks_the_can(teleop, side):
    teleop.reset(seed=3, side=side)
    env = teleop.env
    can = env.can_pos + (0, 0, 0.01)
    outward = np.array([0, 0.09 if side == "left" else -0.09, 0])
    over = can + outward
    over[2] = teleop.target(side)[0][2] + 0.03
    move(teleop, side, over, 30)
    move(teleop, side, can + outward, 25)
    move(teleop, side, can, 25)
    teleop.toggle_hand(side)
    for _ in range(20):
        teleop.tick()
    assert env.can_contact_force() > 0.5
    move(teleop, side, can + (0, 0, 0.08), 25)
    assert env.can_pos[2] > M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT + 0.05


def test_targets_are_hidden_from_policy_cameras(teleop):
    m = teleop.env.model
    groups = {int(m.geom_group[g]) for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("_target")}
    assert groups == {M.TELEOP_GROUP}


def test_keyboard_moves_target_and_closes_hand(teleop):
    from h2d_skill.training import teleop as T

    teleop.reset(seed=0)
    keys = T.KeyboardCommands(teleop)
    start, _ = teleop.target("left")
    for key in (T.KEY_UP, T.KEY_UP, T.KEY_LEFT, T.KEY_PAGE_DOWN):
        keys.handle(key)
    np.testing.assert_allclose(teleop.target("left")[0] - start, [0.02, 0.01, -0.01], atol=1e-9)
    keys.handle(T.KEY_HOME)
    keys.handle(T.KEY_HOME)
    assert teleop.closure_goal["left"] == pytest.approx(0.5)
    keys.handle(T.KEY_INSERT)
    keys.handle(T.KEY_HOME)
    assert keys.side == "right" and teleop.closure_goal["right"] == pytest.approx(0.25)
    for _ in range(30):
        teleop.tick()
    assert teleop.closure["left"] == pytest.approx(0.5)
