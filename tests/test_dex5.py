import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import model as M
from h2d_skill.sim.ik import ArmIK


@pytest.fixture(scope="module")
def model():
    return M.build_model("tabletop", hands="dex5")


def test_hand_layout_matches_the_data_sheet():
    for side in dex5.SIDES:
        lay = dex5.layout(side)
        assert len(lay.joints) == 20 and len(lay.driven) == 16 and len(lay.coupled) == 4
        names = [t.name.rsplit("_", 1)[0] for t in dex5.taxels(side)]
        assert len(names) == 94
        assert names.count("palm") == 10
        for finger in dex5.FINGERS:
            assert names.count(f"{finger}_tip") == 6 and names.count(f"{finger}_pad") == 6
            assert names.count(f"{finger}_root") == (0 if finger == "thumb" else 6)


def test_model_has_actuators_sensors_and_couplings(model):
    assert model.nsensor >= 2 * 94
    assert model.neq == 8
    d = mujoco.MjData(model)
    lay = dex5.layout("right")
    follower, leader, ratio = lay.coupled[0]
    d.ctrl[model.actuator(leader).id] = 1.0
    mujoco.mj_step(model, d, 600)
    q = {n: d.qpos[model.joint(n).qposadr[0]] for n in (follower, leader)}
    assert q[leader] > 0.5 and q[follower] == pytest.approx(ratio * q[leader], abs=0.05)


def test_palms_face_each_other(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    left, right = d.site("left_grasp").xpos, d.site("right_grasp").xpos
    assert left[1] > 0.1 and right[1] < -0.1
    for side, sign in (("left", -1), ("right", 1)):
        wrist = d.body(f"{side}_wrist_yaw_link").xpos
        assert sign * (d.site(f"{side}_grasp").xpos[1] - wrist[1]) > 0.02  # grasp point toward the body centre


@pytest.mark.parametrize("side", dex5.SIDES)
def test_scripted_power_grasp_lifts_the_can_and_is_felt(model, side):
    m, d = model, mujoco.MjData(model)
    sign = 1.0 if side == "left" else -1.0
    can_q = m.joint("can_free").qposadr[0]
    can_dof = m.joint("can_free").dofadr[0]
    d.qpos[can_q:can_q + 3] = (3.0, 3.0, 0.5)  # out of the way while the arm retracts
    ik = ArmIK(m, side)
    arm = [m.actuator(n).id for n in C.arm_joints(side)]
    other = "right" if side == "left" else "left"
    other_arm = [m.actuator(n).id for n in C.arm_joints(other)]
    held = {n: m.actuator(n).id for n in C.HELD_JOINTS}
    hand = {n: m.actuator(n).id for n in dex5.layout(side).driven}
    tactile = dex5.Tactile(m, side)
    mujoco.mj_forward(m, d)
    ik.sync(d.qpos)
    _, quat = ik.pose()
    q_other = d.qpos[[m.joint(n).qposadr[0] for n in C.arm_joints(other)]].copy()
    opened, closed = dex5.open_hand(side), dex5.closed_hand(side)

    def command(q, closure):
        d.ctrl[arm], d.ctrl[other_arm] = q, q_other
        for n, v in C.HELD_JOINTS.items():
            d.ctrl[held[n]] = v
        for n, a in hand.items():
            d.ctrl[a] = (1 - closure) * opened[n] + closure * closed[n]

    def move(target, closure, steps):
        start = ik.data.site_xpos[ik.site].copy()
        for i in range(1, steps + 1):
            q, _ = ik.solve(start + (np.asarray(target) - start) * i / steps, quat, iters=10)
            command(q, closure)
            mujoco.mj_step(m, d, 20)

    move([0.28, sign * 0.20, 1.12], 0, 40)
    d.qpos[can_q:can_q + 7] = (0.45, sign * 0.20, M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT, 1, 0, 0, 0)
    d.qvel[can_dof:can_dof + 6] = 0
    mujoco.mj_forward(m, d)
    can = d.qpos[can_q:can_q + 3].copy()
    outer = np.array([0.0, sign * 0.12, 0.0])
    move(can + outer + [0, 0, 0.05], 0, 40)
    move(can + outer, 0, 20)
    move(can, 0, 30)
    for k in range(1, 26):
        q, _ = ik.solve(can, quat, iters=5)
        command(q, k / 25)
        mujoco.mj_step(m, d, 20)
    z0 = d.qpos[can_q + 2]
    move(can + [0, 0, 0.10], 1, 40)
    for _ in range(30):
        mujoco.mj_step(m, d, 20)

    assert d.qpos[can_q + 2] - z0 > 0.07
    assert d.xmat[m.body("can").id][8] > 0.95  # upright
    regions = [r for r, f in tactile.by_region(d).items() if f > 0.5]
    assert "palm" in regions and len(regions) >= 3, regions
    assert tactile.forces(d).sum() > 5.0
