import warnings

import mujoco
import numpy as np
import pytest

from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M


def test_tube_specs_follow_bd_nominal_sizes():
    t = L.TUBES["k2edta_13x75"]
    assert (t.outer_diameter, t.length, t.draw_volume) == (0.013, 0.075, 4.0e-6)
    assert t.fill_height() < t.length
    assert 0.005 < t.mass < 0.015  # 4 mL of blood is about 4.2 g


def test_rack_holes_fit_13mm_tubes():
    centers = L.RACK_D13.hole_centers()
    assert centers.shape == (50, 2)
    px, py = L.RACK_D13.pitch
    assert min(px, py) > L.RACK_D13.hole > L.TUBES["sst_13x100"].outer_diameter


def test_tubes_stand_still_in_the_rack():
    rack, tubes = L.rack_with_tubes(L.demo_layout())
    origin = np.array([0.56, 0.0, M.TABLE_TOP_Z])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = M.build_spec("tabletop", hands="dex5")
        L.add_mujoco(spec, rack, origin)
        for obj, rel in tubes:
            L.add_mujoco(spec, obj, origin + rel)
        m = spec.compile()
    d = mujoco.MjData(m)
    can = m.joint("can_free").qposadr[0]
    d.qpos[can:can + 3] = (3.0, 3.0, 0.5)
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, 1200)
    for obj, _ in tubes:
        assert d.body(obj.name).xmat[8] > 0.99


def test_random_fill_is_reproducible_and_moves_the_centre_of_mass():
    _, a = L.rack_with_tubes(L.demo_layout(), seed=7)
    _, b = L.rack_with_tubes(L.demo_layout(), seed=7)
    _, full = L.rack_with_tubes(L.demo_layout())
    volumes = [o.mass for o, _ in a]
    assert volumes == [o.mass for o, _ in b]
    assert len(set(round(v, 6) for v in volumes)) == len(volumes)
    for (obj, _), (ref, _) in zip(a, full):
        assert obj.mass <= ref.mass
        assert L.center_of_mass(obj)[2] >= L.center_of_mass(ref)[2] - 1e-9  # less liquid: cap weighs more
        level = next(p for p in obj.primitives if p.material == "blood")
        assert level.size[0] < L.TUBES["k2edta_13x75"].inner_radius


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.005, -0.005), (-0.005, 0.005)])
def test_right_dex5_lifts_a_tube_from_the_table(offset):
    """Scripted pick of a loose 13x75 tube beside the rack (as isaac/record_reference.py)."""
    from h2d_skill.sim import constants as C
    from h2d_skill.sim import dex5
    from h2d_skill.sim.ik import ArmIK

    side, spec_tube = "right", L.TUBES["k2edta_13x75"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = M.build_spec("tabletop", hands="dex5")
        rack, tubes = L.rack_with_tubes(L.demo_layout(), seed=7)
        origin = np.array([0.56, 0.0, M.TABLE_TOP_Z])
        for obj, rel in [(rack, np.zeros(3))] + tubes:
            L.add_mujoco(spec, obj, origin + rel)
        L.add_mujoco(spec, L.tube(spec_tube, "picked", spec_tube.draw_volume * 0.6),
                     [0.42 + offset[0], -0.10 + offset[1], M.TABLE_TOP_Z])
        m = spec.compile()
    d = mujoco.MjData(m)
    can = m.joint("can_free").qposadr[0]
    d.qpos[can:can + 3] = (3.0, 3.0, 0.5)
    mujoco.mj_forward(m, d)
    ik = ArmIK(m, side, site=f"{side}_grasp_tube")
    ik.sync(d.qpos)
    _, quat = ik.pose()
    arm = [m.actuator(n).id for n in C.arm_joints(side)]
    other = [m.actuator(n).id for n in C.arm_joints("left")]
    q_other = d.qpos[[m.joint(n).qposadr[0] for n in C.arm_joints("left")]].copy()
    hand = {n: m.actuator(n).id for n in dex5.layout(side).driven}
    opened, closed = dex5.open_hand(side, "tube"), dex5.closed_hand(side, "tube")

    def move(target, closure, steps):
        start = ik.data.site_xpos[ik.site].copy()
        for i in range(1, steps + 1):
            q, _ = ik.solve(start + (np.asarray(target) - start) * i / steps, quat, iters=10)
            d.ctrl[arm], d.ctrl[other] = q, q_other
            for n, v in C.HELD_JOINTS.items():
                d.ctrl[m.actuator(n).id] = v
            for n, a in hand.items():
                d.ctrl[a] = (1 - closure) * opened[n] + closure * closed[n]
            mujoco.mj_step(m, d, 20)

    grasp = np.array([0.42, -0.10, M.TABLE_TOP_Z + 0.045])  # where the tube should be
    tube_q = m.joint("picked_free").qposadr[0]
    z0 = d.qpos[tube_q + 2]
    move([0.28, -0.20, 1.12], 0, 40)
    move(grasp + [0, -0.12, 0.05], 0, 40)
    move(grasp + [0, -0.12, 0], 0, 20)
    move(grasp, 0, 30)
    move(grasp, 0, 15)
    for k in range(1, 26):
        move(grasp, k / 25, 1)
    move(grasp + [0, 0, 0.10], 1, 40)
    move(grasp + [0, 0, 0.10], 1, 30)
    assert d.qpos[tube_q + 2] - z0 > 0.09
    assert d.xmat[m.body("picked").id][8] > 0.95  # upright


@pytest.mark.parametrize(("round_bottom", "seats"), [(False, False), (True, True)])
def test_a_round_bottom_is_led_into_the_hole_by_its_rim(round_bottom, seats):
    """A tube let go 5 mm above a hole, 2 mm off its centre, with MuJoCo's stiffest contacts at this
    time step: the flat end stays on the top plate (0.5 mm of play a side), the round one goes in."""
    t = L.TUBES["sst_13x100"]
    origin = np.array([0.56, 0.0, M.TABLE_TOP_Z])
    hole = L.RACK_D13.hole_centers()[22]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = M.build_spec("tabletop", hands="dex5")
        L.add_mujoco(spec, L.rack(), origin)
        L.add_mujoco(spec, L.tube(t, "dropped", round_bottom=round_bottom),
                     origin + [hole[0] + 0.002, hole[1], L.RACK_D13.size[2] + 0.005])
        m = spec.compile()
    assert m.geom("dropped_body").type == (mujoco.mjtGeom.mjGEOM_CAPSULE if round_bottom else mujoco.mjtGeom.mjGEOM_CYLINDER)
    for g in range(m.ngeom):
        if m.geom(g).name.startswith(("rack", "dropped_")):
            m.geom_solref[g, 0], m.geom_solimp[g, :2] = 0.004, (0.97, 0.99)
    d = mujoco.MjData(m)
    can = m.joint("can_free").qposadr[0]
    d.qpos[can:can + 3] = (3.0, 3.0, 0.5)
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, 1800)
    q = m.joint("dropped_free").qposadr[0]
    result = L.seated(d.qpos[q:q + 3], d.body("dropped").xmat.reshape(3, 3)[:, 2], origin[:2] + hole,
                      origin[2] + L.RACK_D13.plate, t.outer_diameter)
    assert result["in_hole"] is seats
