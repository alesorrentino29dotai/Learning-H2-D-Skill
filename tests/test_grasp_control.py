"""Closed-loop grasp controller (sim/grasp_control.py) and its URDF model, in MuJoCo."""

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np
import pytest

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import model as M
from h2d_skill.sim.kinematics import UrdfModel

ISAAC = Path(__file__).resolve().parents[1] / "isaac"
sys.path.insert(0, str(ISAAC))


@pytest.fixture(scope="module")
def urdf(tmp_path_factory) -> Path:
    import export_urdf

    return export_urdf.build(tmp_path_factory.mktemp("urdf"))


def test_urdf_model_matches_mujoco(urdf):
    """Link poses, grasp point Jacobian and gravity torques, at random joint positions."""
    kin = UrdfModel(str(urdf))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = M.build_model("tabletop", hands="dex5")
    m.body_gravcomp[:] = 0
    d = mujoco.MjData(m)
    lay = dex5.layout("right")
    arm, hand = C.arm_joints("right"), list(lay.driven)
    names = {m.joint(i).name for i in range(m.njnt)}
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = {n: float(rng.uniform(*m.jnt_range[m.joint(n).id]) * 0.6) for n in arm + hand}
        q["waist_pitch_joint"] = float(rng.uniform(-0.3, 0.0))
        full = kin.positions(q)
        d.qpos[:] = 0
        for n, v in full.items():
            if n in names:
                d.qpos[m.joint(n).qposadr[0]] = v
        mujoco.mj_forward(m, d)
        poses = kin.fk(q)
        for body in ("right_wrist_yaw_link", lay.base, "right_hand_Link_53R"):
            np.testing.assert_allclose(poses[body][:3, 3], d.body(body).xpos, atol=1e-6)
            np.testing.assert_allclose(poses[body][:3, :3], d.body(body).xmat.reshape(3, 3), atol=1e-6)
        site = np.array(dex5.TUBE_GRASP_POINT) * [1, 1, lay.palm_sign]
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, jacr, m.site("right_grasp_tube").id)
        dofs = [m.joint(n).dofadr[0] for n in arm]
        np.testing.assert_allclose(kin.jacobian(q, lay.base, site, arm), np.vstack([jacp[:, dofs], jacr[:, dofs]]), atol=1e-6)
        gravity = kin.gravity(q, arm + hand)
        bias = {n: d.qfrc_bias[m.joint(n).dofadr[0]] for n in full if n in names}
        for follower, leader, ratio in lay.coupled:
            bias[leader] += ratio * bias[follower]
        for n in arm + hand:
            assert gravity[n] == pytest.approx(bias[n], abs=1e-6)


@pytest.mark.parametrize(("kind", "offset"), [("tube", (0.0, 0.0)), ("tube", (0.02, -0.02)), ("can", (-0.02, 0.02))])
def test_closed_loop_grasp_follows_the_object(urdf, kind, offset):
    """Object moved 2-3 cm from where the scene puts it: the controller sees it and lifts it,
    with real gravity on the arm compensated by its feed-forward torque."""
    import grasp_mujoco

    result, log, _, _, _ = grasp_mujoco.run(kind, offset, render=False, urdf=urdf)
    assert result["phase"] == "done"
    assert result["lift_m"] > 0.08
    assert result["upright"] > 0.95
    assert max(e["site_error_mm"] for e in log if e["phase"] == "hold") < 5.0


@pytest.mark.parametrize(("pick", "hole", "seed"), [((2, 7), (2, 3), 7), ((1, 6), (1, 2), 7)])
def test_tube_from_one_rack_hole_into_another(urdf, pick, hole, seed):
    """13x100 tube pinched from above out of a rack full of tubes and put into another hole:
    it ends upright, on the rack's base, centred in the hole within 1 mm, and neither the hand
    nor the tube touched any other tube."""
    import grasp_mujoco

    result, _, _, _, _ = grasp_mujoco.run("rack", render=False, urdf=urdf, pick=pick, hole=hole, seed=seed)
    assert result["phase"] == "done", result
    assert result["in_hole"], result
    assert result["upright"] > 0.99
    assert result["touched_others"] == {}, result["touched_others"]
