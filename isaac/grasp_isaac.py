"""Closed-loop grasp (grasp_control.py) in Isaac Sim: the same controller as grasp_mujoco.py.

    ./python.sh /work/isaac/grasp_isaac.py /work/usd/h2d_dex5/h2d_dex5.usda \
        /work/isaac/build/h2d_dex5/h2d_dex5.urdf /work/isaac/build/grasp_tube/scene.json /work/out [dx dy]

Scene from grasp_mujoco.py's scene.json (`dx dy`: the object moved by that much, m). The
Isaac side of the low-level commands:
- gravity is switched back on for the arms and hands (the USD has it off), the controller
  compensates it with the feed-forward torque, as in MuJoCo;
- kp / kd go to the joint drives, q to their targets, tau is applied as a joint effort before
  every physics step;
- the tactile force per finger is the normal force of PhysX's contact report between the
  hand's links and the object (as check_tactile.py), mean over the control period: a single
  step's report is mostly zero impulses with spikes while the hand moves.
Scene `rack`: takes the tube out of its hole and puts it into another (grasp_mujoco.py),
with the scene's approach, lift and grasp; contacts of the hand or the tube with any other
tube are recorded (`touched_others`: largest normal force, N), as in MuJoCo.
Writes `frames.npz` (RTX, the camera of the MuJoCo video) and `log.json`; prints RESULT.
"""

import json
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 640, "height": 480})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from lab_usd import LabStage  # noqa: E402
from pxr import PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "h2d_skill" / "sim"))
from grasp_control import GraspController, Observation, finger_of  # noqa: E402
import labware as L  # noqa: E402

usd, urdf, scene_path, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
offset = np.array([float(v) for v in sys.argv[5:7]]) if len(sys.argv) > 6 else np.zeros(2)
out.mkdir(parents=True, exist_ok=True)
saved = json.load(open(scene_path))
scene, config = saved["scene"], saved["config"]
DT = 1.0 / 600.0
SUBSTEPS = 20  # 30 Hz control
place = scene.get("place")
MAX_TIME = 40.0 if place else 20.0

stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, scene["floor_z"]]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()
lab = LabStage(stage, scene.get("pet_ior", 1.575))
lab.lights()
lab.table(scene["table"])
if "can" in scene:
    spec = scene["can"]
    can = UsdGeom.Cylinder.Define(stage, "/World/Lab/can")
    can.CreateAxisAttr("Z")
    can.CreateRadiusAttr(spec["radius"])
    can.CreateHeightAttr(2 * spec["half_height"])
    lab.place(can.GetPrim(), scene["object_start"][:3])
    UsdPhysics.CollisionAPI.Apply(can.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(can.GetPrim())
    UsdPhysics.MassAPI.Apply(can.GetPrim()).CreateMassAttr(spec["mass"])
    lab.bind(can.GetPrim(), lab.material("can", (0.85, 0.12, 0.12), "can", friction=spec["friction"]))
else:
    lab.objects(scene["objects"])
target_path = f"/World/Lab/{scene['target']}"
# Torsional friction of the fingertip pads on the cap: PhysX contacts are points and a tube
# held between two tips swung about the pinch axis for 10 s and more; MuJoCo has it (condim 4,
# 0.02 m on the hand). A 5 mm pad, MEASURE.
TORSION_PATCH = float(os.environ.get("H2D_TORSION_PATCH", 0.005))
# Fingertip / cap friction: the hand's material is 1.5 with "max" combine, so 1.5 on the cap
# (also MuJoCo's max). H2D_GRIP_FRICTION sets both, for sensitivity runs. MEASURE.
GRIP_FRICTION = os.environ.get("H2D_GRIP_FRICTION")
if GRIP_FRICTION is not None:
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MaterialAPI) and (prim.GetName() == "finger" or prim.GetName().startswith("cap_")):
            UsdPhysics.MaterialAPI(prim).GetStaticFrictionAttr().Set(float(GRIP_FRICTION))
            UsdPhysics.MaterialAPI(prim).GetDynamicFrictionAttr().Set(float(GRIP_FRICTION))
for prim in stage.GetPrimAtPath(target_path).GetChildren() if stage.GetPrimAtPath(target_path) else ():
    if prim.GetName().endswith("_cap") and prim.HasAPI(UsdPhysics.CollisionAPI):
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateMinTorsionalPatchRadiusAttr(TORSION_PATCH)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateTorsionalPatchRadiusAttr(TORSION_PATCH)
if offset.any():  # move the object, without telling the controller
    xform = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(target_path))
    translate = xform.GetXformVectors(0)[0]
    xform.SetTranslate((translate[0] + offset[0], translate[1] + offset[1], translate[2]))

# Gravity back on for the arms and hands; contact report on the hand's links.
side = config["side"]
arm_links = ("shoulder", "elbow", "wrist", "hand")
finger_of_path, weighted = {}, 0
for prim in stage.Traverse():
    name = prim.GetName()
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or not name.startswith(("left_", "right_")):
        continue
    if any(f"_{k}" in name for k in arm_links):
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).GetDisableGravityAttr().Set(False)
        weighted += 1
    if name.startswith(f"{side}_hand_"):
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        finger_of_path[str(prim.GetPath())] = finger_of(name)

SimulationManager.setup_simulation(dt=DT, device="cpu")
robot = Articulation("/World/H2D/Geometry")
picked = RigidPrim(target_path)
rgb = lab.camera("reference", scene["camera"], 640, 480)
touch: dict[int, float] = {}  # impulse per finger, summed over the control period
other = {"impulse": 0.0}  # object against anything but the hand (rack, table): for the log
others = {f"/World/Lab/{n}": n for n in scene.get("others", [])}
touched: dict[str, float] = {}  # "mover/other tube" -> largest normal force, N
touched_t: dict[str, float] = {}
clock = {"t": 0.0}
PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(target_path)).CreateThresholdAttr(0.0)


def on_report(headers, points, *_):
    for header in headers:
        a0, a1 = str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1))
        if a0 in others or a1 in others:  # the hand or the tube against another tube
            tube, mover = (a0, a1) if a0 in others else (a1, a0)
            if mover == target_path or mover in finger_of_path:
                force = sum(abs(float(np.array(points[k].impulse, dtype=float) @ np.array(points[k].normal, dtype=float)))
                            for k in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data)) / DT
                if force > 0.0:  # PhysX also reports pairs within the contact offset, with no force
                    key = f"{mover.rsplit('/', 1)[-1]}/{others[tube]}"
                    touched[key] = max(touched.get(key, 0.0), force)
                    touched_t.setdefault(key, round(clock["t"], 3))
            continue
        hand = a0 if a1 == target_path else a1 if a0 == target_path else None
        if hand is not None and hand not in finger_of_path:
            for k in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                p = points[k]
                other["impulse"] += abs(float(np.array(p.impulse, dtype=float) @ np.array(p.normal, dtype=float)))
            continue
        if hand not in finger_of_path:
            continue
        f = finger_of_path[hand]
        for k in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
            p = points[k]
            touch[f] = touch.get(f, 0.0) + abs(float(np.array(p.impulse, dtype=float) @ np.array(p.normal, dtype=float)))


subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_report)
app_utils.play()
for _ in range(30):  # let the renderer compile the materials (OmniGlass) before the run starts
    app.update()
rep.orchestrator.step(rt_subframes=16, pause_timeline=True, delta_time=0.0)

dofs = list(robot.dof_names)
index = {n: i for i, n in enumerate(dofs)}
held = {n: v for n, v in config["held"].items() if n in index}
targets = np.asarray(robot.get_dof_positions().numpy()).reshape(-1).copy()
for n, v in held.items():
    targets[index[n]] = v
kp0, kd0 = (np.asarray(g.numpy()).reshape(-1) for g in robot.get_dof_gains())
print("GAINS before", {n: (round(float(kp0[index[n]]), 3), round(float(kd0[index[n]]), 3))
                       for n in (config["arm"][0], config["arm"][5], config["hand_driven"][5])}, flush=True)
extra = {k: scene[k] for k in ("approach", "lift", "in_hole") if k in scene}
controller = GraspController(urdf, config, scene["grasp_offset"], place=place, **extra)
gains = None
efforts = np.zeros(len(dofs))
frames, poses = [], []
start_z = None
t = 0.0
while not controller.finished and t < MAX_TIME:
    q = np.asarray(robot.get_dof_positions().numpy()).reshape(-1)
    position, orientation = picked.get_world_poses()
    pose = np.concatenate([np.asarray(position.numpy()).reshape(-1), np.asarray(orientation.numpy()).reshape(-1)])
    if start_z is None:
        start_z = float(pose[2])
    poses.append([round(float(v), 5) for v in pose])
    cmd = controller.step(Observation({n: float(q[index[n]]) for n in config["arm"] + config["other_arm"] + config["hand_driven"]},
                                      pose, {f: v / (SUBSTEPS * DT) for f, v in touch.items()}))
    touch.clear()
    controller.log[-1]["other_n"] = round(other["impulse"] / (SUBSTEPS * DT), 2)
    other["impulse"] = 0.0
    kp, kd = kp0.copy(), kd0.copy()
    for n, c in cmd.items():
        targets[index[n]] = c.q
        kp[index[n]], kd[index[n]] = c.kp, c.kd
        efforts[index[n]] = c.tau
    if gains is None or not (np.array_equal(gains[0], kp) and np.array_equal(gains[1], kd)):
        robot.set_dof_gains(kp.reshape(1, -1), kd.reshape(1, -1))
        gains = (kp, kd)
    robot.set_dof_position_targets(targets.reshape(1, -1))
    for _ in range(SUBSTEPS):
        robot.set_dof_efforts(efforts.reshape(1, -1))
        SimulationManager.step()
    t += SUBSTEPS * DT
    clock["t"] = t
    rep.orchestrator.step(rt_subframes=2, pause_timeline=True, delta_time=0.0)
    image = np.asarray(rgb.get_data())
    if image.size:
        frames.append(image[..., :3].copy())

position, orientation = picked.get_world_poses()
final = np.concatenate([np.asarray(position.numpy()).reshape(-1), np.asarray(orientation.numpy()).reshape(-1)])
_, qx, qy, _ = final[3:7]
for entry, pose in zip(controller.log, poses):
    entry["object"] = pose
result = {"simulator": "isaac", "object": scene["kind"], "offset_m": offset.round(3).tolist(), "phase": controller.phase,
          "attempts": controller.attempt, "time_s": round(t, 2), "lift_m": round(float(final[2] - start_z), 3),
          "upright": round(float(1 - 2 * (qx * qx + qy * qy)), 3), "touch_n": controller.log[-1]["touch"],
          "weighted_links": weighted, "frames": len(frames), "torsion_patch_m": TORSION_PATCH,
          "grip_friction": float(GRIP_FRICTION) if GRIP_FRICTION else None, "hand_gains": config["hand_gains"]}
if place:
    result["hole_error_mm"] = round(1000 * float(np.linalg.norm(final[:2] - np.array(place["hole"]))), 2)
    result["bottom_above_base_mm"] = round(1000 * float(final[2] - scene["base_z"]), 2)
    qw, qx, qy, qz = final[3:7]
    axis = [2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)]
    result.update(L.seated(final[:3], axis, place["hole"], scene["base_z"], place["tube_diameter"]))
    result["inserts"] = getattr(controller, "inserts", 0)
    result["touched_others"] = {k: round(v, 2) for k, v in touched.items()}
    result["first_touch_s"] = min(touched_t.values(), default=None)
    result["touch_t"] = touched_t
np.savez_compressed(out / "frames.npz", frames=np.stack(frames) if frames else np.zeros((0, 480, 640, 3), np.uint8))
(out / "log.json").write_text(json.dumps({"result": result, "log": controller.log}))
print("RESULT " + json.dumps(result), flush=True)
app.close()
