"""Dex5 tactile sensors in Isaac Sim, and the same check as tactile_probe_mujoco.py.

    ./python.sh /work/isaac/check_tactile.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json

The contacts come from PhysX's own contact report, not from Isaac's contact sensor
(isaacsim.sensors.experimental.physics): with the same contacts in place, the sensor returned
zero impulses, while PhysX's report gave the forces that balance the finger joint torques.
Each sensing link reports its contacts; each contact point is assigned to the box (the same
boxes as the MuJoCo touch sites) it falls in, with its normal force |impulse . normal| / dt.

The right hand closes around a fixed can-sized cylinder for 2 s; prints one JSON line starting
with RESULT, with the torque of the finger joints as a check: the contact forces must balance
it (MuJoCo's tactile_probe_mujoco.py prints the same).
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
import omni.physx  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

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
for link in by_link:
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(links[link])).CreateThresholdAttr(0.0)
link_of_path = {path: name for name, path in links.items() if name in by_link}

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


contacts: list[tuple[str, np.ndarray, float]] = []  # link, world position, normal force


def on_report(headers, points, *_):
    contacts.clear()
    for header in headers:
        bodies = (str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1)))
        link = next((link_of_path[b] for b in bodies if b in link_of_path), None)
        if link is None:
            continue
        for k in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
            point = points[k]
            impulse, normal = np.array(point.impulse, dtype=float), np.array(point.normal, dtype=float)
            contacts.append((link, np.array(point.position, dtype=float), abs(float(impulse @ normal)) / DT))


subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_report)
SimulationManager.step()  # one more step, reported
torques = np.asarray(robot.get_dof_projected_joint_forces().numpy()).reshape(-1)

forces = np.zeros(len(taxels))
unassigned = 0
cache = UsdGeom.XformCache()
for link, position, normal_force in contacts:
    world_to_link = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(links[link])).GetInverse()).T
    point = world_to_link @ np.append(position, 1.0)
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
    "active_taxels": int((forces > 0.098).sum()), "contacts": len(contacts), "outside_sensors": unassigned,
    "contact_force_n": round(sum(f for _, _, f in contacts), 2),
    "finger_torques_nm": {j: round(float(torques[dofs.index(j)]), 3) for j in data[side]["closed"]},
    "regions_n": {k: round(v, 2) for k, v in regions.items() if v > 0.098},
}
print("RESULT " + json.dumps(result), flush=True)
app.close()
