"""Replays a MuJoCo reference grasp in Isaac Sim, renders it, and compares the outcome.

    ./python.sh /work/isaac/replay.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/reference/trajectory.json /work/out

Same scene as record_reference.py (table, can or rack and tubes, camera), same joint targets
every 1/30 s, 600 Hz physics. Writes `frames.npz` (RGB frames from the reference camera, RTX
real time) and `track.json` (the picked object's pose per frame), and prints one JSON line
starting with RESULT with the object's lift and tilt at the end.
"""

import json
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 640, "height": 480})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from lab_usd import LabStage  # noqa: E402
from pxr import UsdGeom, UsdPhysics  # noqa: E402

usd, trajectory_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
trajectory = json.load(open(trajectory_path))
scene, ticks = trajectory["scene"], trajectory["ticks"]
DT = 1.0 / 600.0
SUBSTEPS = round(trajectory["dt"] / DT)

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, scene["floor_z"]]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()
lab = LabStage(stage, scene.get("pet_ior", 1.575))
lab.lights()
lab.table(scene["table"])

if "can" in scene:  # the tabletop can: a plain cylinder
    spec = scene["can"]
    can = UsdGeom.Cylinder.Define(stage, "/World/Lab/can")
    can.CreateAxisAttr("Z")
    can.CreateRadiusAttr(spec["radius"])
    can.CreateHeightAttr(2 * spec["half_height"])
    lab.place(can.GetPrim(), ticks[0]["object"][:3])
    UsdPhysics.CollisionAPI.Apply(can.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(can.GetPrim())
    UsdPhysics.MassAPI.Apply(can.GetPrim()).CreateMassAttr(spec["mass"])
    lab.bind(can.GetPrim(), lab.material("can", (0.85, 0.12, 0.12), "can", friction=spec["friction"]))
else:
    lab.objects(scene["objects"])
target_path = f"/World/Lab/{scene['target']}"

SimulationManager.setup_simulation(dt=DT, device="cpu")
robot = Articulation("/World/H2D/Geometry")
picked = RigidPrim(target_path)
rgb = lab.camera("reference", scene["camera"], 640, 480)

app_utils.play()
for _ in range(30):  # let the renderer compile the materials (OmniGlass) before the run starts
    app.update()
rep.orchestrator.step(rt_subframes=16, pause_timeline=True, delta_time=0.0)
dofs = list(robot.dof_names)
index = {n: i for i, n in enumerate(dofs)}
target = np.asarray(robot.get_dof_positions().numpy()).reshape(-1).copy()
missing = sorted(set(ticks[0]["targets"]) - set(index))
frames, track, positions = [], [], []  # positions: joint positions before each tick's targets
for tick in ticks:
    for joint, value in tick["targets"].items():
        if joint in index:
            target[index[joint]] = value
    robot.set_dof_position_targets(target.reshape(1, -1))
    for _ in range(SUBSTEPS):
        SimulationManager.step()
    rep.orchestrator.step(rt_subframes=2, pause_timeline=True, delta_time=0.0)
    image = np.asarray(rgb.get_data())
    if image.size:
        frames.append(image[..., :3].copy())
    actual = np.asarray(robot.get_dof_positions().numpy()).reshape(-1)
    positions.append({n: round(float(actual[index[n]]), 5) for n in tick["targets"] if n in index})
    position, orientation = picked.get_world_poses()
    track.append(np.concatenate([np.asarray(position.numpy()).reshape(-1), np.asarray(orientation.numpy()).reshape(-1)]))

np.savez_compressed(out / "frames.npz", frames=np.stack(frames) if frames else np.zeros((0, 480, 640, 3), np.uint8))
final = track[-1]
_, qx, qy, _ = final[3:7]
result = {
    "simulator": "isaac", "object": scene["target"], "frames": len(frames), "missing_joints": missing,
    "lift_m": round(float(final[2] - ticks[0]["object"][2]), 3),
    "upright": round(float(1 - 2 * (qx * qx + qy * qy)), 3),  # z component of the object's axis
    "reference": trajectory["result"],
}
(out / "track.json").write_text(json.dumps({"object": [t.round(5).tolist() for t in track], "positions": positions}))
print("RESULT " + json.dumps(result), flush=True)
app.close()
