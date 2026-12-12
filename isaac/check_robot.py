"""Loads the H2-D + Dex5 USD in Isaac Sim and checks it the way the MuJoCo model is checked.

    ./python.sh /work/isaac/check_robot.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json

Checks, headless:
- the articulation loads with the expected joints;
- holding the home pose for 2 s keeps every joint within 0.05 rad (drives, gravity, limits);
- closing both hands reaches the closed posture and the coupled distal joints follow their
  leader with the assumed ratio;
- simulation speed.
Prints one JSON line starting with RESULT.
"""

import json
import sys
import time

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

usd, postures_path = sys.argv[1], sys.argv[2]
postures = json.load(open(postures_path))
DT = 1.0 / 600.0  # same timestep as the MuJoCo model

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, -0.087]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
# One robot: the CPU pipeline is about 3x faster than the GPU one (per-step overhead).
SimulationManager.setup_simulation(dt=DT, device="cpu")

robot = Articulation("/World/H2D/Geometry")  # where Isaac Sim 6.0.1's importer puts the articulation root

app_utils.play()
app.update()
names = list(robot.dof_names)
index = {n: i for i, n in enumerate(names)}
result = {"usd": usd, "dofs": len(names), "articulation": robot.paths[0] if hasattr(robot, "paths") else None}


def positions() -> np.ndarray:
    return np.asarray(robot.get_dof_positions().numpy()).reshape(-1)


def hold(target: np.ndarray, seconds: float) -> float:
    robot.set_dof_position_targets(target.reshape(1, -1))
    steps = int(seconds / DT)
    start = time.perf_counter()
    for _ in range(steps):
        SimulationManager.step()
    return (time.perf_counter() - start) / (steps * DT)  # wall seconds per simulated second


home = positions().copy()
wall_per_sim = hold(home, 2.0)
drift = np.abs(positions() - home)
result["home_max_drift_rad"] = round(float(drift.max()), 4)
result["home_worst_joint"] = names[int(drift.argmax())]
result["realtime_factor"] = round(1.0 / wall_per_sim, 2)

target = positions().copy()
for side in ("left", "right"):
    for joint, value in postures[side]["closed"].items():
        if joint in index:
            target[index[joint]] = value
hold(target, 2.0)
q = positions()
hand_errors, coupling_errors = {}, {}
for side in ("left", "right"):
    errors = [abs(q[index[j]] - v) for j, v in postures[side]["closed"].items() if j in index]
    hand_errors[side] = round(float(max(errors)), 3) if errors else None
    coupling = [abs(q[index[f]] - r * q[index[l]]) for f, l, r in postures[side]["coupled"] if f in index and l in index]
    coupling_errors[side] = round(float(max(coupling)), 3) if coupling else None
result["hand_closing_max_error_rad"] = hand_errors
result["coupling_max_error_rad"] = coupling_errors
result["missing_hand_joints"] = sorted(
    j for side in ("left", "right") for j in postures[side]["closed"] if j not in index)
print("RESULT " + json.dumps(result), flush=True)
app.close()
