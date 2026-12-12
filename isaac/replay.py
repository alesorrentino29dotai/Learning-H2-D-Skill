"""Replays the MuJoCo reference grasp in Isaac Sim, renders it, and compares the outcome.

    ./python.sh /work/isaac/replay.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/reference/trajectory.json /work/out

Same scene as record_reference.py (table, can, camera), same joint targets every 1/30 s, 600 Hz
physics. Writes `frames.npz` (RGB frames from the reference camera, rendered with RTX) and
prints one JSON line starting with RESULT with the can's lift and tilt at the end.
"""

import json
import math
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
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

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

UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(900.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2500.0)
UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-40.0, 25.0, 0.0))


def surface(path: str, rgb, friction: float | None = None) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if friction is not None:
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction)
        physics.CreateDynamicFrictionAttr(friction)
    return material


def bind(prim, material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


table = scene["table"]
top = UsdGeom.Cube.Define(stage, "/World/Table")
top.CreateSizeAttr(1.0)
api = UsdGeom.XformCommonAPI(top.GetPrim())
api.SetTranslate(Gf.Vec3d(*table["center"]))
api.SetScale(Gf.Vec3f(*(2 * h for h in table["half_size"])))
UsdPhysics.CollisionAPI.Apply(top.GetPrim())
bind(top.GetPrim(), surface("/World/Looks/Wood", (0.72, 0.58, 0.42), friction=1.0))

can_spec = scene["can"]
can = UsdGeom.Cylinder.Define(stage, "/World/Can")
can.CreateAxisAttr("Z")
can.CreateRadiusAttr(can_spec["radius"])
can.CreateHeightAttr(2 * can_spec["half_height"])
x, y, z, *_ = ticks[0]["can"]
UsdGeom.XformCommonAPI(can.GetPrim()).SetTranslate(Gf.Vec3d(x, y, z))
UsdPhysics.CollisionAPI.Apply(can.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(can.GetPrim())
UsdPhysics.MassAPI.Apply(can.GetPrim()).CreateMassAttr(can_spec["mass"])
bind(can.GetPrim(), surface("/World/Looks/Red", (0.85, 0.12, 0.12), friction=can_spec["friction"]))

cam_spec = scene["camera"]
camera = UsdGeom.Camera.Define(stage, "/World/Camera")
h_aperture = 20.955
v_aperture = h_aperture * 480 / 640
camera.CreateHorizontalApertureAttr(h_aperture)
camera.CreateVerticalApertureAttr(v_aperture)
camera.CreateFocalLengthAttr((v_aperture / 2) / math.tan(math.radians(cam_spec["fovy"]) / 2))
camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam_spec["position"]), Gf.Vec3d(*cam_spec["lookat"]), Gf.Vec3d(0, 0, 1))
camera.AddTransformOp().Set(view.GetInverse())

SimulationManager.setup_simulation(dt=DT, device="cpu")
robot = Articulation("/World/H2D/Geometry")
can_prim = RigidPrim("/World/Can")
render_product = rep.create.render_product("/World/Camera", (640, 480))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach([render_product])

app_utils.play()
app.update()
dofs = list(robot.dof_names)
index = {n: i for i, n in enumerate(dofs)}
target = np.asarray(robot.get_dof_positions().numpy()).reshape(-1).copy()
missing = sorted(set(ticks[0]["targets"]) - set(index))
frames, can_track = [], []
for k, tick in enumerate(ticks):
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
    position, orientation = can_prim.get_world_poses()
    can_track.append(np.concatenate([np.asarray(position.numpy()).reshape(-1), np.asarray(orientation.numpy()).reshape(-1)]))

np.savez_compressed(out / "frames.npz", frames=np.stack(frames) if frames else np.zeros((0, 480, 640, 3), np.uint8))
final = can_track[-1]
w, qx, qy, qz = final[3:7]
upright = 1 - 2 * (qx * qx + qy * qy)  # z component of the can's axis
result = {
    "simulator": "isaac", "frames": len(frames), "missing_joints": missing,
    "can_lift_m": round(float(final[2] - ticks[0]["can"][2]), 3), "can_upright": round(float(upright), 3),
    "reference": trajectory["result"],
}
(out / "can_track.json").write_text(json.dumps([c.round(5).tolist() for c in can_track]))
print("RESULT " + json.dumps(result), flush=True)
app.close()
