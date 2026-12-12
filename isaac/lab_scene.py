"""Lab scene in Isaac Sim: the H2-D with Dex5 hands, a table, the D13 rack and Vacutainer tubes.

    ./python.sh /work/isaac/lab_scene.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/lab_scene.json /work/out

Builds the same objects as MuJoCo (exported by export_lab.py), lets the tubes settle in the
rack for 2 s, renders the close and wide cameras with RTX, and prints one RESULT line with the
same settling check as MuJoCo. Materials:
- tube: PET with NVIDIA's OmniGlass MDL, index of refraction 1.575 (secondary source), as a
  thin-walled surface: the 0.8 mm wall barely bends light, and a thin-walled glass shows the
  liquid inside without nesting two refracting volumes, which RTX handles poorly;
- blood: dark red, opaque, glossy, its level set by the tube's random volume;
- cap: the BD colour; rack: natural polypropylene, matte off-white.
Renders each camera twice: RTX real time and path traced (`<camera>_rt`, `<camera>_pt`).
"""

import json
import math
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
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

usd, scene_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
scene = json.load(open(scene_path))
DT = 1.0 / 600.0
FRICTION = {"pp": 0.4, "pet": 0.5, "cap": 0.9}

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, scene["floor_z"]]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(350.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(900.0)
UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-50.0, 20.0, 0.0))

materials: dict[str, UsdShade.Material] = {}


def material(key: str, rgba, kind: str) -> UsdShade.Material:
    path = f"/World/Looks/{key}"
    if path in materials:
        return materials[path]
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    if kind == "pet":
        shader.SetSourceAsset("OmniGlass.mdl", "mdl")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.98, 1.0))
        shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(float(scene["pet_ior"]))
        shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for output in ("surface", "volume", "displacement"):
            getattr(mat, f"Create{output.capitalize()}Output")("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        add_friction(mat, kind)
        materials[path] = mat
        return mat
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set({"pp": 0.75, "cap": 0.45, "blood": 0.15}.get(kind, 0.5))
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    add_friction(mat, kind)
    materials[path] = mat
    return mat


def add_friction(mat: UsdShade.Material, kind: str) -> None:
    if kind in FRICTION:
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(FRICTION[kind])
        physics.CreateDynamicFrictionAttr(FRICTION[kind])


def place(prim, pos, scale=None) -> None:
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*pos))
    if scale is not None:
        api.SetScale(Gf.Vec3f(*scale))


table = UsdGeom.Cube.Define(stage, "/World/Table")
table.CreateSizeAttr(1.0)
place(table.GetPrim(), scene["table"]["center"], [2 * h for h in scene["table"]["half_size"]])
UsdPhysics.CollisionAPI.Apply(table.GetPrim())
UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(material("wood", (0.62, 0.46, 0.30), "pp"))

tubes = []
for obj in scene["objects"]:
    root = UsdGeom.Xform.Define(stage, f"/World/Lab/{obj['name']}")
    place(root.GetPrim(), obj["pos"])
    if not obj["fixed"]:
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass.CreateMassAttr(obj["mass"])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*obj["com"]))
        tubes.append(obj["name"])
    for p in obj["primitives"]:
        path = f"{root.GetPath()}/{p['name']}"
        if p["kind"] == "box":
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(1.0)
            place(geom.GetPrim(), p["pos"], [2 * s for s in p["size"]])
        else:
            geom = UsdGeom.Cylinder.Define(stage, path)
            geom.CreateAxisAttr("Z")
            geom.CreateRadiusAttr(p["size"][0])
            geom.CreateHeightAttr(2 * p["size"][1])
            place(geom.GetPrim(), p["pos"])
        if p["collide"]:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        key = p["material"] if p["material"] in ("pp", "pet", "blood") else 'cap_' + ''.join(f'{round(c * 255):02x}' for c in p['rgba'][:3])
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material(key, p["rgba"], p["material"]))


def camera(name: str, spec: dict, width: int, height: int):
    cam = UsdGeom.Camera.Define(stage, f"/World/Camera_{name}")
    h_ap = 20.955
    v_ap = h_ap * height / width
    cam.CreateHorizontalApertureAttr(h_ap)
    cam.CreateVerticalApertureAttr(v_ap)
    cam.CreateFocalLengthAttr((v_ap / 2) / math.tan(math.radians(spec["fovy"]) / 2))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*spec["position"]), Gf.Vec3d(*spec["lookat"]), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    product = rep.create.render_product(str(cam.GetPath()), (width, height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach([product])
    return annotator


SimulationManager.setup_simulation(dt=DT, device="cpu")
annotators = {name: camera(name, spec, 960, 720) for name, spec in scene["cameras"].items()}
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
