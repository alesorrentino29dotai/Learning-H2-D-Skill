"""Exports the lab scene (table, D13 rack, Vacutainer tubes) for lab_scene.py in Isaac Sim.

    uv run python isaac/export_lab.py isaac/build/lab_scene.json

Same objects and positions as in MuJoCo, from `sim/labware.py`, and the reference results of
the same settling check in MuJoCo (tubes standing in the rack for 2 s).
"""
import json
import sys
import warnings

import mujoco
import numpy as np

from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M

SEED = 7  # random liquid volume in each tube
RACK_POS = np.array([0.56, 0.0, M.TABLE_TOP_Z])

# Loose tubes standing on the table in a row beside the rack (the rack hides the liquid level).
LOOSE_X = (0.50, 0.54, 0.58, 0.62)
LOOSE_Y = 0.085

rack, tubes = L.rack_with_tubes(L.demo_layout(), seed=SEED)
tubes = [(obj, RACK_POS + rel) for obj, rel in tubes]
rng = np.random.default_rng(SEED + 1)
for i, (x, kind) in enumerate(zip(LOOSE_X, ("k2edta_13x75", "sst_13x100", "k2edta_13x75", "sst_13x100"))):
    t = L.TUBES[kind]
    loose = L.tube(t, f"tube_loose_{i}", t.draw_volume * rng.uniform(*L.FILL_RANGE))
    tubes.append((loose, np.array([x, LOOSE_Y, M.TABLE_TOP_Z])))
placed = [(rack, RACK_POS)] + tubes


def fill_fraction(obj: L.LabObject) -> float:
    kind = next(k for k in L.TUBES if obj.mass <= L.TUBES[k].mass + 1e-9 and abs(
        obj.primitives[0].size[1] * 2 - L.TUBES[k].length) < 1e-9)
    liquid = next((p.mass for p in obj.primitives if p.material == "blood"), 0.0)
    return liquid / L.BLOOD_DENSITY / L.TUBES[kind].draw_volume

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    spec = M.build_spec("tabletop", hands="dex5")
    for obj, pos in placed:
        L.add_mujoco(spec, obj, pos)
    m = spec.compile()
d = mujoco.MjData(m)
can = m.joint("can_free").qposadr[0]
d.qpos[can:can + 3] = (3.0, 3.0, 0.5)
mujoco.mj_forward(m, d)
names = [obj.name for obj, _ in tubes]
start = {n: d.body(n).xpos.copy() for n in names}
mujoco.mj_step(m, d, 1200)
reference = {
    "max_tilt_deg": round(max(float(np.degrees(np.arccos(np.clip(d.body(n).xmat[8], -1, 1)))) for n in names), 2),
    "max_drop_mm": round(max(float(start[n][2] - d.body(n).xpos[2]) * 1000 for n in names), 2),
}
data = {
    "objects": L.as_dict(placed),
    "table": {"center": [*M.TABLE_CENTER_XY, M.TABLE_TOP_Z - M.TABLE_HALF[2]], "half_size": list(M.TABLE_HALF)},
    "floor_z": M.FLOOR_Z, "pet_ior": L.PET_IOR, "seed": SEED,
    "fill_fraction": {obj.name: round(fill_fraction(obj), 3) for obj, _ in tubes},
    "cameras": {
        "close": {"position": [0.32, -0.30, 1.22], "lookat": (RACK_POS + [0, 0, 0.05]).tolist(), "fovy": 40.0},
        "side": {"position": [0.58, 0.40, M.TABLE_TOP_Z + 0.08],
                 "lookat": [0.56, LOOSE_Y, M.TABLE_TOP_Z + 0.045], "fovy": 35.0},
        "wide": {"position": [1.75, -1.05, 1.55], "lookat": [0.35, 0.0, 0.95], "fovy": 45.0},
    },
    "mujoco_reference": reference,
}
out = sys.argv[1] if len(sys.argv) > 1 else "isaac/build/lab_scene.json"
with open(out, "w") as f:
    json.dump(data, f)
print(f"{out}: {len(placed)} objects; MuJoCo after 2 s: {reference}")
