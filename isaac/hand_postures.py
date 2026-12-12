"""Writes what the Isaac scripts need from the MuJoCo model, so both use the same numbers:
open and closed Dex5 postures, couplings, the 94 tactile sensors per hand (link, position in
the link frame, radius), and the reference object of the tactile check.

    uv run python isaac/hand_postures.py isaac/build/hand_postures.json
"""
import json
import sys

import mujoco

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import model as M

out = sys.argv[1] if len(sys.argv) > 1 else "isaac/build/hand_postures.json"
data = {}
for side in dex5.SIDES:
    lay = dex5.layout(side)
    data[side] = {
        "open": dex5.open_hand(side), "closed": dex5.closed_hand(side),
        "coupled": [[f, l, r] for f, l, r in lay.coupled],
        # Same boxes as the MuJoCo touch sites: centre and orientation in the link frame,
        # half sizes; a contact counts for the box it falls in.
        "taxels": [{"name": t.name, "link": lay.prefix + t.body, "pos": list(t.pos), "quat": list(t.quat),
                    "half_size": list(t.size)} for t in dex5.taxels(side)],
    }
# Tactile check: a fixed upright cylinder of the can's size, centred on the right grasp point
# of the robot in its zero pose (same world frame in MuJoCo and Isaac: base at the origin).
m = M.build_model("tabletop", hands="dex5")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
data["probe"] = {"side": "right", "center": d.site("right_grasp").xpos.tolist(),
                 "radius": M.CAN_RADIUS, "half_height": M.CAN_HALF_HEIGHT,
                 "held_joints": C.HELD_JOINTS}
with open(out, "w") as f:
    json.dump(data, f, indent=1)
print(f"{out}: {sum(len(data[s]['taxels']) for s in dex5.SIDES)} taxels, probe at {data['probe']['center']}")
