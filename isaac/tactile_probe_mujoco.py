"""The tactile check of check_tactile.py, in MuJoCo: close the right Dex5 around a fixed
can-sized cylinder for 2 s and report the force per sensor region.

    uv run python isaac/tactile_probe_mujoco.py isaac/build/hand_postures.json
"""
import json
import sys
import warnings

import mujoco
import numpy as np

from h2d_skill.sim import dex5
from h2d_skill.sim import model as M


def run(probe: dict) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec = M.build_spec("tabletop", hands="dex5")
        spec.worldbody.add_geom(
            name="probe", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=probe["center"],
            size=[probe["radius"], probe["half_height"], 0], group=M.SCENE_GROUP,
            friction=[1.5, 0.02, 0.001], condim=4, solref=M.GRASP_SOLREF, solimp=M.GRASP_SOLIMP,
        )
        m = spec.compile()
    d = mujoco.MjData(m)
    can = m.joint("can_free").qposadr[0]
    d.qpos[can:can + 3] = (3.0, 3.0, 0.5)  # the scene's own can out of the way
    side = probe["side"]
    mujoco.mj_forward(m, d)
    hold = {a: d.qpos[m.joint(m.actuator(a).name).qposadr[0]] for a in range(m.nu)
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
            and m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1]}
    for a, q in hold.items():
        d.ctrl[a] = q
    for name, value in dex5.closed_hand(side).items():
        d.ctrl[m.actuator(name).id] = value
    mujoco.mj_step(m, d, 1200)
    tactile = dex5.Tactile(m, side)
    raw = tactile.forces(d, raw=True)
    regions: dict[str, float] = {}
    for name, value in zip(tactile.names, raw):
        regions[name.rsplit("_", 1)[0]] = regions.get(name.rsplit("_", 1)[0], 0.0) + float(value)
    # All hand-probe contacts, normal force, whether or not a sensor covers them (as Isaac's
    # contact_force_n), and the finger joint torques they balance.
    probe_id, force = m.geom("probe").id, np.zeros(6)
    contact_force = 0.0
    for i, c in enumerate(d.contact[:d.ncon]):
        if probe_id in (c.geom1, c.geom2):
            mujoco.mj_contactForce(m, d, i, force)
            contact_force += abs(force[0])
    torques = {n: round(float(d.actuator_force[m.actuator(n).id]), 3) for n in dex5.closed_hand(side)}
    return {"simulator": "mujoco", "total_n": round(float(raw.sum()), 2), "active_taxels": int((raw > 0.098).sum()),
            "contact_force_n": round(contact_force, 2), "finger_torques_nm": torques,
            "regions_n": {k: round(v, 2) for k, v in regions.items() if v > 0.098}}


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    print("RESULT " + json.dumps(run(data["probe"])))
