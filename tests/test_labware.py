import warnings

import mujoco
import numpy as np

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
