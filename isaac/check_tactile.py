"""Dex5 tactile sensors in Isaac Sim, and the same check as tactile_probe_mujoco.py.

    ./python.sh /work/isaac/check_tactile.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json

Isaac's contact sensor counts the contacts within a sphere around its centre; the 94 sensors
of the Dex5-1P tile the surface in boxes, and spheres either leave gaps between them or
overlap and count a contact twice. So each sensing link gets one contact sensor that reports
every contact of the link, and each contact is then assigned to the box (the same boxes as
the MuJoCo touch sites) it falls in, with its normal force. The right hand closes around a
fixed can-sized cylinder for 2 s; prints one JSON line starting with RESULT.
"""

import json
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.physics import Contact, ContactSensor  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

usd, data_path = sys.argv[1], sys.argv[2]
data = json.load(open(data_path))
probe = data["probe"]
side = probe["side"]
DT = 1.0 / 600.0

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, -0.087]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()

# Fixed can-sized cylinder with the grasp friction of the MuJoCo model.
cylinder = UsdGeom.Cylinder.Define(stage, "/World/Probe")
cylinder.CreateAxisAttr("Z")
cylinder.CreateRadiusAttr(probe["radius"])
cylinder.CreateHeightAttr(2 * probe["half_height"])
UsdGeom.XformCommonAPI(cylinder.GetPrim()).SetTranslate(Gf.Vec3d(*probe["center"]))
UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
material = UsdShade.Material.Define(stage, "/World/ProbeMaterial")
physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
physics_material.CreateStaticFrictionAttr(1.5)
physics_material.CreateDynamicFrictionAttr(1.5)
UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(
    material, UsdShade.Tokens.weakerThanDescendants, "physics")


def rotation(quat_wxyz) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


links = {prim.GetName(): str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
taxels = data[side]["taxels"]
by_link: dict[str, list[int]] = {}
for i, taxel in enumerate(taxels):
    by_link.setdefault(taxel["link"], []).append(i)
link_sensors = {
    link: ContactSensor(Contact.create(f"{links[link]}/tactile", min_threshold=0.0, max_threshold=1.0e6,
                                       radius=-1.0, translations=np.zeros((1, 3))))
    for link in by_link
}

SimulationManager.setup_simulation(dt=DT, device="cpu")
robot = Articulation("/World/H2D/Geometry")
app_utils.play()
app.update()
dofs = list(robot.dof_names)
target = np.asarray(robot.get_dof_positions().numpy()).reshape(-1).copy()
for joint, value in data[side]["closed"].items():
    target[dofs.index(joint)] = value
robot.set_dof_position_targets(target.reshape(1, -1))
for _ in range(int(2.0 / DT)):
    SimulationManager.step()


def vec(v) -> np.ndarray:
    return np.array([v["x"], v["y"], v["z"]]) if isinstance(v, dict) else np.asarray(v, dtype=float)


forces = np.zeros(len(taxels))
contacts_seen = unassigned = 0
cache = UsdGeom.XformCache()
for link, sensor in link_sensors.items():
    world_to_link = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(links[link])).GetInverse()).T
    for contact in sensor.get_raw_data():
        contacts_seen += 1
        point = world_to_link @ np.append(vec(contact["position"]), 1.0)
        normal_force = abs(float(vec(contact["impulse"]) @ vec(contact["normal"]))) / max(float(contact["dt"]), 1e-9)
        for i in by_link[link]:
            t = taxels[i]
            local = rotation(t["quat"]).T @ (point[:3] - np.array(t["pos"]))
            if np.all(np.abs(local) <= np.array(t["half_size"])):
                forces[i] += normal_force
                break
        else:
            unassigned += 1

regions: dict[str, float] = {}
for t, value in zip(taxels, forces):
    region = t["name"].rsplit("_", 1)[0]
    regions[region] = regions.get(region, 0.0) + float(value)
result = {
    "simulator": "isaac", "sensors": len(taxels), "total_n": round(float(forces.sum()), 2),
    "active_taxels": int((forces > 0.098).sum()), "contacts": contacts_seen, "outside_sensors": unassigned,
    "regions_n": {k: round(v, 2) for k, v in regions.items() if v > 0.098},
}
print("RESULT " + json.dumps(result), flush=True)
app.close()
