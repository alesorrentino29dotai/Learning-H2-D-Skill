"""Converts the exported URDF to USD with Isaac Sim's URDF importer. Runs inside Isaac Sim.

    ./python.sh /work/isaac/import_usd.py /work/build/h2d_dex5/h2d_dex5.urdf /work/build/usd

Drives get the same PD gains as the MuJoCo model (sim/model.py, sim/dex5.py), so that the two
simulators can be compared joint by joint. After the import, two fixes are written into the
root layer of the USD:
- the coupled distal finger joints lose their drive: the `mimic` constraint moves them, and a
  drive of their own fights it and makes the simulation diverge within 30 steps;
- gravity is switched off on every link, hands included (as `gravcomp` in MuJoCo; Unitree's
  own Isaac configuration does it for the body): it stands in for the gravity feed-forward of
  the real arm controller, which also carries the weight of the Dex5 hand (about 1 kg, which
  otherwise sags the grasp point by 2 cm, too much for a 13 mm tube);
- the robot never goes to sleep (sleep threshold 0): weightless links that rest against an
  object fall asleep in PhysX, and sleeping bodies report no contacts to the tactile sensors;
- the hand links collide through a convex decomposition of their meshes instead of one convex
  hull: the hull of the palm fills its hollow, where a 13 mm tube has to sit;
- the hand links get a physics material with friction 1.5, combined with the other body's by
  taking the larger value, as MuJoCo does with its finger friction of 1.5 (PhysX would
  otherwise average with a default of 0.5);
- every joint gets an armature of 0.01, the generic value of unitree_mujoco that the MuJoCo
  model uses too. Without it the Dex5 finger links (down to 4 g) make PhysX diverge as soon
  as the fingers move.
"""

import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

urdf, out = sys.argv[1], sys.argv[2]
stiffness = {
    ".*_(shoulder_.*|elbow)_joint": 140.0, ".*_wrist_.*_joint": 50.0,  # xr_teleoperate H2 arm gains
    ".*_hand_.*": 1.5,  # Dex3 SDK example gain, assumed for the Dex5
    "waist_heave_joint": 40000.0, "waist_pitch_joint": 5000.0, "head_.*_joint": 200.0,
    ".*_wheel_roll_joint": 0.0,
}
damping = {
    ".*_(shoulder_.*|elbow)_joint": 3.0, ".*_wrist_.*_joint": 2.0, ".*_hand_.*": 0.1,
    "waist_heave_joint": 4000.0, "waist_pitch_joint": 500.0, "head_.*_joint": 15.0,
    ".*_wheel_roll_joint": 5.0,
}
config = URDFImporterConfig(
    urdf_path=urdf, usd_path=out, fix_base=True, collision_type="Convex Hull", allow_self_collision=False,
    joint_drive_type="force", joint_target_type="position",
    override_joint_stiffness=stiffness, override_joint_damping=damping,
)
path = URDFImporter(config).import_urdf()

import os  # noqa: E402
import re  # noqa: E402

from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade  # noqa: E402

FOLLOWER = re.compile(r".*_hand_Pitch_[2-5]4[LR]$")
stage = Usd.Stage.Open(path)
released = weightless = armatured = rubbed = decomposed = 0
# Under the default prim, so that it comes along when the robot is referenced into a scene.
finger_material = UsdShade.Material.Define(stage, stage.GetDefaultPrim().GetPath().AppendPath("PhysicsMaterials/finger"))
friction = UsdPhysics.MaterialAPI.Apply(finger_material.GetPrim())
friction.CreateStaticFrictionAttr(1.5)
friction.CreateDynamicFrictionAttr(1.5)
PhysxSchema.PhysxMaterialAPI.Apply(finger_material.GetPrim()).CreateFrictionCombineModeAttr("max")
for prim in stage.Traverse():
    name = prim.GetName()
    if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(0.01)
        armatured += 1
    if FOLLOWER.match(name) and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
        drive = UsdPhysics.DriveAPI(prim, "angular")
        drive.GetStiffnessAttr().Set(0.0)
        drive.GetDampingAttr().Set(0.0)
        released += 1
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateSleepThresholdAttr(0.0)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateDisableGravityAttr(True)
        body.CreateSleepThresholdAttr(0.0)
        weightless += 1
        if "_hand_" in name:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                finger_material, UsdShade.Tokens.weakerThanDescendants, "physics")
            rubbed += 1
stage.GetRootLayer().Save()
# The collision meshes live in the instanced prototypes of the importer's payload.
instances = Usd.Stage.Open(os.path.join(os.path.dirname(path), "payloads", "instances.usda"))
for prim in instances.Traverse():
    if prim.HasAPI(UsdPhysics.MeshCollisionAPI) and "_hand_" in str(prim.GetPath()):
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set(UsdPhysics.Tokens.convexDecomposition)
        decomposed += 1
instances.GetRootLayer().Save()
print(f"USD written: {path} ({released} follower drives released, gravity off on {weightless} links, "
      f"armature on {armatured} joints, finger friction on {rubbed} hand links, "
      f"convex decomposition on {decomposed} hand meshes)", flush=True)
app.close()
