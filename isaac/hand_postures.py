"""Writes the open and closed Dex5 postures and the couplings, for check_robot.py."""
import json
import sys

from h2d_skill.sim import dex5

out = sys.argv[1] if len(sys.argv) > 1 else "isaac/build/hand_postures.json"
data = {side: {"open": dex5.open_hand(side), "closed": dex5.closed_hand(side),
               "coupled": [[f, l, r] for f, l, r in dex5.layout(side).coupled]} for side in dex5.SIDES}
with open(out, "w") as f:
    json.dump(data, f, indent=1)
print(f"{out}: {sum(len(v['closed']) for v in data.values())} targets")
