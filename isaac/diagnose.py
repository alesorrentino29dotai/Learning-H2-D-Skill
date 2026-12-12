"""Steps the imported robot and reports when and where the state first becomes non-finite."""
import sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import GroundPlane
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from pxr import UsdPhysics, PhysxSchema

usd = sys.argv[1]
dt = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 1 / 600
stage_utils.set_stage_units(meters_per_unit=1.0)
GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, -0.087]])
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/H2D")
stage = stage_utils.get_current_stage()
masses, drives, mimics = [], [], 0
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.MassAPI):
        m = UsdPhysics.MassAPI(prim)
        masses.append((prim.GetName(), m.GetMassAttr().Get(), m.GetDiagonalInertiaAttr().Get()))
    for kind in ("angular", "linear"):
        if prim.HasAPI(UsdPhysics.DriveAPI, kind):
            d = UsdPhysics.DriveAPI(prim, kind)
            drives.append((prim.GetName(), kind, d.GetStiffnessAttr().Get(), d.GetDampingAttr().Get(), d.GetMaxForceAttr().Get()))
    if "Mimic" in " ".join(str(s) for s in prim.GetAppliedSchemas()):
        mimics += 1
import re
FOLLOWER = re.compile(r".*_hand_Pitch_[2-5]4[LR]$")
released = 0
if "--release-followers" in sys.argv:
    for prim in stage.Traverse():
        if FOLLOWER.match(prim.GetName()) and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            d = UsdPhysics.DriveAPI(prim, "angular")
            d.GetStiffnessAttr().Set(0.0)
            d.GetDampingAttr().Set(0.0)
            released += 1
print("SCHEMA released follower drives", released)
armatured = 0
if "--armature" in sys.argv:
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(0.01)
            armatured += 1
print("SCHEMA armature on", armatured, "joints")
if "--iters" in sys.argv:
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            api.CreateSolverPositionIterationCountAttr(32)
            api.CreateSolverVelocityIterationCountAttr(4)
            print("SCHEMA iterations set on", prim.GetPath())
print("SCHEMA masses", len(masses), "min mass", min((m for _, m, _ in masses if m), default=None), "mimic joints", mimics)
print("SCHEMA small masses", [(n, m, i) for n, m, i in masses if m is not None and m < 0.02][:8])
print("SCHEMA drives sample", [d for d in drives if "hand" in d[0]][:3], [d for d in drives if "shoulder" in d[0]][:1], [d for d in drives if "heave" in d[0]])
device = "cpu" if "--cpu" in sys.argv else "cuda"
SimulationManager.setup_simulation(dt=dt, device=device)
robot = Articulation("/World/H2D/Geometry")
app_utils.play()
app.update()
names = list(robot.dof_names)
print("DOFS", names[:6], "...")
q0 = np.asarray(robot.get_dof_positions().numpy()).reshape(-1).copy()
target = q0.copy()
if "--close" in sys.argv:
    import json
    postures = json.load(open("/work/isaac/build/hand_postures.json"))
    for side in ("left", "right"):
        for j, v in postures[side]["closed"].items():
            target[names.index(j)] = v
robot.set_dof_position_targets(target.reshape(1, -1))
import time
t0 = time.perf_counter()
step = getattr(SimulationManager, "step", None)
print("STEP API", step is not None)
for k in range(1, 601):
    if step is not None:
        step()
    else:
        app.update()
    q = np.asarray(robot.get_dof_positions().numpy()).reshape(-1)
    if not np.isfinite(q).all() or k in (1, 10, 100, 600):
        bad = [names[i] for i in np.where(~np.isfinite(q))[0]][:6]
        dq = np.nan_to_num(np.abs(q - target), nan=99)
        print(f"STEP {k}: finite={np.isfinite(q).all()} max drift {dq.max():.4f} at {names[int(dq.argmax())]} bad {bad}")
        if not np.isfinite(q).all():
            break
print(f"TIME {device} {(time.perf_counter()-t0)/(k*dt):.2f} wall s per sim s over {k} steps")
app.close()
