"""Lab scene in Isaac Sim: the H2-D with Dex5 hands, a table, the D13 rack and Vacutainer tubes.

    ./python.sh /work/isaac/lab_scene.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/lab_scene.json /work/out

Builds the same objects as MuJoCo (exported by export_lab.py), lets the tubes settle in the
rack for 2 s, renders the close and wide cameras with RTX, and prints one RESULT line with the
same settling check as MuJoCo. Objects and materials come from lab_usd.py.
Renders each camera twice: RTX real time and path traced (`<camera>_rt`, `<camera>_pt`).
"""

import json
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 960, "height": 720})

import carb  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from lab_usd import LabStage  # noqa: E402

usd, scene_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
scene = json.load(open(scene_path))
DT = 1.0 / 600.0

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, scene["floor_z"]]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()
lab = LabStage(stage, scene["pet_ior"])
lab.lights()
lab.table(scene["table"])
tubes = lab.objects(scene["objects"])

SimulationManager.setup_simulation(dt=DT, device="cpu")
annotators = {name: lab.camera(name, spec, 960, 720) for name, spec in scene["cameras"].items()}
bodies = RigidPrim([f"/World/Lab/{n}" for n in tubes])
app_utils.play()
app.update()
start, _ = bodies.get_world_poses()
start = np.asarray(start.numpy())
for _ in range(int(2.0 / DT)):
    SimulationManager.step()
end, quats = bodies.get_world_poses()
end, quats = np.asarray(end.numpy()), np.asarray(quats.numpy())
axis_z = 1 - 2 * (quats[:, 1] ** 2 + quats[:, 2] ** 2)
images = {}
settings = carb.settings.get_settings()
for mode, render_mode, subframes in (("rt", "RaytracedLighting", 8), ("pt", "PathTracing", 64)):
    settings.set("/rtx/rendermode", render_mode)
    settings.set("/rtx/pathtracing/spp", 4)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=subframes, pause_timeline=True, delta_time=0.0)
    images.update({f"{name}_{mode}": np.asarray(a.get_data())[..., :3].copy() for name, a in annotators.items()})
np.savez_compressed(out / "lab_frames.npz", **images)
result = {
    "simulator": "isaac", "tubes": len(tubes),
    "max_tilt_deg": round(float(np.degrees(np.arccos(np.clip(axis_z, -1, 1))).max()), 2),
    "max_drop_mm": round(float((start[:, 2] - end[:, 2]).max() * 1000), 2),
    "mujoco_reference": scene["mujoco_reference"],
}
print("RESULT " + json.dumps(result), flush=True)
app.close()
