"""The rack task of rack_task.py in Isaac Sim: the same episode `spec`, the same two policy
cameras, state, touch and motors, with PhysX and RTX in place of MuJoCo.

`IsaacScene` is a `rack_task.Scene`: it first builds the MuJoCo scene of the spec (the "twin")
and takes from it everything that defines the episode, then builds the same in a USD stage:
- the rack, the tubes with their liquids, the coloured caps, the frame around the hole, the
  table, the floor and the sky, read from the MuJoCo model (labware objects, geoms, textures);
- the robot's USD (import_usd.py) with gravity back on for arms and hands, as grasp_isaac.py;
- fingertip / cap friction and the hand's kp from the spec; the spec's torsional friction (a
  MuJoCo coefficient, m) becomes a PhysX torsional patch radius, TORSION_RATIO of it: the pair
  the README's sensitivity runs put side by side (0.02 m and 5 mm), not a measured equivalence;
- the scene camera and the wrist camera with MuJoCo's pose, field of view, clipping and size;
- v9 (spec "labels"): the printed labels around the rack, textured quads with the PNGs MuJoCo
  uses, and the rack's close-up camera (rack_task.RACK_VIEW), at the MuJoCo camera's pose.

Physics runs in Isaac only. After every control period the robot's joints and the tubes' poses
are copied into the twin's `MjData` (never stepped), so that what reads the state does it with
rack_task's own code: `result()` (in the hole, lifted, where it ended), the distance to the cap,
and `mujoco_views()`, the images MuJoCo renders of Isaac's state. `IsaacScene.IMAGES` chooses
which of the two renderers the policy sees ("isaac" or "mujoco": Isaac's physics either way).

Touch: PhysX's contact report between the right hand's links and anything else, normal force
per part (palm, thumb .. little) as the mean over the last control period (20 physics steps;
MuJoCo's is the one step at the frame: a single PhysX step is mostly zeros and spikes).

Must be imported after `SimulationApp` exists. One scene per process.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for extra in (os.environ.get("H2D_PYDEPS"), str(HERE), str(HERE.parent / "src")):
    if extra and extra not in sys.path:
        sys.path.append(extra)
os.environ.setdefault("MUJOCO_GL", "egl")

import grasp_mujoco as G  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.physx  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import rack_task as T  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from lab_usd import LabStage, linear  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

from h2d_skill.sim import dex5  # noqa: E402
from h2d_skill.sim import labware as L  # noqa: E402
from h2d_skill.sim import model as M  # noqa: E402
from h2d_skill.sim.grasp_control import Observation, finger_of  # noqa: E402

MujocoScene = T.Scene  # by its own name: the client puts IsaacScene in rack_task.Scene's place
DT = M.TIMESTEP  # physics step, as MuJoCo's
TORSION_RATIO = float(os.environ.get("H2D_TORSION_RATIO", 0.25))  # PhysX patch radius / MuJoCo torsional friction
TORSION_PATCH = os.environ.get("H2D_TORSION_PATCH")  # m: one patch radius for every episode instead (grasp_isaac.py's is 0.005)
SUBFRAMES = int(os.environ.get("H2D_SUBFRAMES", 4))  # RTX frames per image: the real-time renderer accumulates over frames
# Look of the scene. "mujoco": flat colours, MuJoCo's lights, floor and sky, no tone mapping (as
# close to the images the policy was trained on as RTX gets). "rtx": glass tubes, dome and sun
# of lab_usd.py, Isaac's default tone mapping (what Isaac shows if nothing is matched).
LOOK = os.environ.get("H2D_LOOK", "mujoco")
# Light levels of the "mujoco" look: MuJoCo adds its lights in display space and clips, RTX works in
# linear light, so the levels are fitted, not derived: two renders of one state at (1, 0.4) and (0.4, 1)
# give each pixel's share of dome and of directional light, and 1.15 / 0.85 is the pair nearest to
# MuJoCo's render of that state (mean absolute difference 14 grey levels of 255 on both cameras).
AMBIENT = float(os.environ.get("H2D_AMBIENT", 1.15))
LIGHT = float(os.environ.get("H2D_LIGHT", 0.85))
# Light levels of the "rtx" look with visual_rand's "look" (IsaacScene._room): the dome and the lamp at
# a look's factor 1, before its exposure
ROOM_LIGHT = float(os.environ.get("H2D_ROOM_LIGHT", 420.0))
LAMP = float(os.environ.get("H2D_LAMP", 950.0))
AUTO_EXPOSURE = 0.7  # the table top's brightest channel (display value) above which the exposure comes down in proportion


def srgb_to_linear(rgb) -> tuple[float, ...]:
    """MuJoCo's colours are display values; USD's are linear light."""
    c = np.asarray(rgb[:3], float)
    return tuple(float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


class FlatLab(LabStage):
    """lab_usd's objects with MuJoCo's flat look: every material a matte colour (the tube's body
    translucent with MuJoCo's alpha), no glass."""

    def material(self, key, rgba, kind, friction=None, roughness=None):
        path = f"/World/Looks/{key}"
        if path in self.materials:
            return self.materials[path]
        if friction is None and kind in ("pp", "pet", "cap"):
            friction = L.FRICTION[kind][0]
        mat = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*srgb_to_linear(rgba)))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        if len(rgba) > 3 and rgba[3] < 1.0:
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if friction is not None:
            physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            physics.CreateStaticFrictionAttr(friction)
            physics.CreateDynamicFrictionAttr(friction)
        self.materials[path] = mat
        return mat


class _Robot:
    """Stands where rack_task.Scene has its MujocoRobot: the measured joints, and the contacts
    with the tubes that must not be touched."""

    def __init__(self, scene: "IsaacScene"):
        self.scene = scene
        self.collisions: dict[str, float] = {}
        self.collision_t: dict[str, float] = {}

    def observe(self) -> Observation:
        s = self.scene
        q = np.asarray(s.articulation.get_dof_positions().numpy()).reshape(-1)
        return Observation(q={n: float(q[s.index[n]]) for n in s.commanded},
                           object_pose=s.d.qpos[s.obj_q:s.obj_q + 7].copy(), touch={})


class IsaacScene(MujocoScene):
    USD = os.environ.get("H2D_USD", "/work/usd/h2d_dex5/h2d_dex5.usda")
    IMAGES = "isaac"  # which renderer's images views() returns to the policy
    WIDE = False  # also build the overview camera (rack_task.OVERVIEW)
    last: "IsaacScene | None" = None
    SUBSTEPS = round(1.0 / (T.C.FPS * DT))

    def __init__(self, spec: dict):
        built = {}
        build_rack = G.build_rack

        def spy(*args, **kwargs):  # the labware objects rack_task.Scene builds and does not keep
            out = build_rack(*args, **kwargs)
            built["placed"], built["others"] = out[2], out[4]
            return out

        G.build_rack = spy
        try:
            super().__init__(spec)
        finally:
            G.build_rack = build_rack
        IsaacScene.last = self  # pi05_mujoco.episode keeps the scene to itself: the client reads its frames here
        self.twin_robot = self.robot
        m, d = self.m, self.d
        self.t = 0.0
        self.frames: list[dict] = []  # per policy frame: both renderers' images, touch, state

        stage_utils.set_stage_units(meters_per_unit=1.0)
        ground = GroundPlane("/World/GroundPlane", positions=[[0.0, 0.0, M.FLOOR_Z]])
        stage_utils.add_reference_to_stage(usd_path=self.USD, path="/World/H2D")
        self.stage = stage = stage_utils.get_current_stage()
        flat = LOOK == "mujoco"
        look = None if flat else spec.get("visual", {}).get("look")  # visual_rand's: the "rtx" look shows it
        lab = (FlatLab if flat else LabStage)(stage, L.PET_IOR)
        self.lab = lab
        if flat:
            self._mujoco_look(ground)
        elif look:
            self._room(look)
        else:
            lab.lights()

        # table, the frame around the hole and the other fixed geoms of the MuJoCo scene
        UsdGeom.Xform.Define(stage, "/World/Fixed")
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            kind = int(m.geom_type[g])
            if body not in ("world", "table", "target") or kind not in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                continue
            if m.geom(g).name.startswith("rack_label_") or m.geom_rgba[g][3] == 0.0:  # textured: _labels(); not shown
                continue
            name = m.geom(g).name or f"{body}_{g}"
            size, pos = m.geom_size[g], d.geom_xpos[g]
            if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
                prim = UsdGeom.Cube.Define(stage, f"/World/Fixed/{name}")
                prim.CreateSizeAttr(1.0)
                lab.place(prim.GetPrim(), [float(v) for v in pos], [2 * float(s) for s in size])
            else:
                prim = UsdGeom.Cylinder.Define(stage, f"/World/Fixed/{name}")
                prim.CreateAxisAttr("Z")
                prim.CreateRadiusAttr(float(size[0]))
                prim.CreateHeightAttr(2 * float(size[1]))
                lab.place(prim.GetPrim(), [float(v) for v in pos])
            collide = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            if collide:
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            friction = float(m.geom_friction[g][0]) if collide else None
            if look and body == "table":
                mat = lab.material(f"fixed_{name}", look["table"], "fixed", friction=friction, roughness=look["table_roughness"])
            else:
                mat = lab.material(f"fixed_{name}", m.geom_rgba[g], "fixed", friction=friction)
            lab.bind(prim.GetPrim(), mat)

        if spec.get("labels"):
            self._labels(m, d)
        objects = L.as_dict(built["placed"])
        for obj in objects:  # the colours of this episode (caps), as set on the model
            for p in obj["primitives"]:
                p["rgba"] = [float(v) for v in m.geom_rgba[m.geom(p["name"]).id]]
        self.free = lab.objects(objects)
        self.target_path = f"/World/Lab/{self.body}"
        # fingertip / cap friction and torsional friction of the spec, on the hand and on the target's cap
        cap = stage.GetPrimAtPath(f"{self.target_path}/{self.body}_cap")
        lab.bind(cap, lab.material("cap_target", m.geom_rgba[m.geom(f"{self.body}_cap").id], "cap", friction=spec["friction"]))
        patch = PhysxSchema.PhysxCollisionAPI.Apply(cap)
        self.torsion_patch = float(TORSION_PATCH) if TORSION_PATCH else TORSION_RATIO * spec["torsion"]
        patch.CreateMinTorsionalPatchRadiusAttr(self.torsion_patch)
        patch.CreateTorsionalPatchRadiusAttr(self.torsion_patch)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.MaterialAPI) and prim.GetName() == "finger":
                UsdPhysics.MaterialAPI(prim).GetStaticFrictionAttr().Set(float(spec["friction"]))
                UsdPhysics.MaterialAPI(prim).GetDynamicFrictionAttr().Set(float(spec["friction"]))

        # gravity back on for the arms and hands (the motors' feed-forward compensates it); contact
        # report on the right hand's links and on the tube
        side = self.config["side"]
        self.part_of_path: dict[str, int] = {}
        for prim in stage.Traverse():
            name = prim.GetName()
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or not name.startswith(("left_", "right_")):
                continue
            if any(f"_{k}" in name for k in ("shoulder", "elbow", "wrist", "hand")):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).GetDisableGravityAttr().Set(False)
            if name.startswith(f"{side}_hand_"):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                self.part_of_path[str(prim.GetPath())] = finger_of(name)
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(self.target_path)).CreateThresholdAttr(0.0)
        self.others = {f"/World/Lab/{n}": n for n in built["others"]}

        SimulationManager.setup_simulation(dt=DT, device="cpu")
        self.articulation = Articulation("/World/H2D/Geometry")
        self.tubes = RigidPrim([f"/World/Lab/{n}" for n in self.free])
        self.tube_q = [m.joint(f"{n}_free").qposadr[0] for n in self.free]

        near, far = float(m.vis.map.znear * m.stat.extent), float(m.vis.map.zfar * m.stat.extent)
        fovy = float(m.vis.global_.fovy)
        self.cam_rack = None
        if self.mounts:  # v12, the robot's own cameras: the head's in the scene camera's place, no rack close-up
            (head_h, head_w), (wrist_h, wrist_w) = T.HEAD_CAMERA["size"], T.WRIST_CAMERA["size"]
            self.cam_scene = self._camera("head", head_w, head_h, T.HEAD_CAMERA["fovy"], near, far)
            self.cam_wrist = self._camera("wrist", wrist_w, wrist_h, T.WRIST_CAMERA["fovy"], near, far)
            for prim in stage.Traverse():  # the head's shell: the camera looks out of a window it does not have
                if prim.GetName() in T.HEAD_CAMERA["hidden"] and prim.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(prim).MakeInvisible()
            self._place_robot_cameras()
        else:
            self.cam_scene = self._camera("scene", T.WIDTH, T.HEIGHT, fovy, near, far)
            self.cam_wrist = self._camera("wrist", T.WIDTH, T.HEIGHT, fovy, near, far)
            self._aim(self.cam_scene[0], self.scene_cam)
        if not self.mounts and spec.get("labels"):  # rack_task.Scene._aim_rack_cam: the eye and the target of MuJoCo's rack_cam
            size = T.RACK_VIEW["size"]
            self.cam_rack = self._camera("rack", size, size, self.rack_fovy, near, far)
            self.cam_rack[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, self.rack_eye)), Gf.Vec3d(*map(float, self.rack_target)),
                                                         Gf.Vec3d(0, 0, 1)).GetInverse())
        self.cam_wide = None
        if self.WIDE:
            h, w = T.OVERVIEW["size"]
            self.cam_wide = self._camera("overview", w, h, fovy, near, far)
            view = mujoco.MjvCamera()
            view.lookat[:] = T.OVERVIEW["lookat"]
            view.distance, view.azimuth, view.elevation = (T.OVERVIEW[k] for k in ("distance", "azimuth", "elevation"))
            self._aim(self.cam_wide[0], view)

        self.impulse = np.zeros(len(T.TOUCH_PARTS))  # per hand part, summed over the control period
        self.force = np.zeros(len(T.TOUCH_PARTS))  # mean normal force over the last control period, N
        self.robot = _Robot(self)
        self._subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_report)

        app_utils.play()
        app = omni.kit.app.get_app()
        for _ in range(30):  # let the renderer compile the materials before the run starts
            app.update()
        rep.orchestrator.step(rt_subframes=16, pause_timeline=True, delta_time=0.0)

        # the start of the MuJoCo episode: joints at the model's initial positions, tubes where they were placed
        self.dofs = list(self.articulation.dof_names)
        self.index = {n: i for i, n in enumerate(self.dofs)}
        self.commanded = self.config["arm"] + self.config["other_arm"] + self.config["hand_driven"]
        self.qadr = {n: m.joint(n).qposadr[0] for n in self.dofs if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        q0 = np.array([d.qpos[self.qadr[n]] if n in self.qadr else 0.0 for n in self.dofs])
        self.targets = q0.copy()
        for n, v in self.config["held"].items():
            if n in self.index:
                self.targets[self.index[n]] = v
        poses = np.array([d.qpos[a:a + 7] for a in self.tube_q])
        for again in (False, True):  # one physics step in between: the renderer shows a state only once physics has stepped from it
            self.articulation.set_dof_positions(q0.reshape(1, -1))
            self.articulation.set_dof_velocities(np.zeros((1, len(self.dofs))))
            self.articulation.set_dof_position_targets(self.targets.reshape(1, -1))
            self.tubes.set_world_poses(positions=poses[:, :3], orientations=poses[:, 3:7])
            self.tubes.set_velocities(linear_velocities=np.zeros((len(self.free), 3)), angular_velocities=np.zeros((len(self.free), 3)))
            if not again:
                SimulationManager.step()
        self.kp0, self.kd0 = (np.asarray(g.numpy()).reshape(-1).copy() for g in self.articulation.get_dof_gains())
        self.gains = None
        self.efforts = np.zeros(len(self.dofs))
        self.impulse[:] = 0.0
        self.robot.collisions.clear()
        self.robot.collision_t.clear()
        self._mirror()

    # ------------------------------------------------------------------ the scene's look
    def _mujoco_look(self, ground) -> None:
        """MuJoCo's floor, sky and lights in the stage, and no tone mapping."""
        import carb

        m, stage = self.m, self.stage
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/tonemap/op", 1)  # linear: no film curve
        settings.set("/rtx/post/histogram/enabled", False)  # no auto exposure
        settings.set("/rtx/raytracing/fractionalCutoutOpacity", True)  # translucent tube bodies
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/GroundPlane")).MakeInvisible()
        tmp = Path(os.environ.get("H2D_TMP", "/tmp")) / f"h2d_look_{os.getpid()}"
        tmp.mkdir(parents=True, exist_ok=True)

        # floor: MuJoCo's checker texture on a quad of the plane's size
        floor = m.geom("floor")
        tex = m.mat_texid[floor.matid[0]][int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]
        w, h, adr = int(m.tex_width[tex]), int(m.tex_height[tex]), int(m.tex_adr[tex])
        Image.fromarray(np.asarray(m.tex_data[adr:adr + w * h * 3]).reshape(h, w, 3)).save(tmp / "floor.png")
        sx, sy = (float(v) for v in floor.size[:2])
        rx, ry = (float(v) for v in m.mat_texrepeat[floor.matid[0]])
        mesh = UsdGeom.Mesh.Define(stage, "/World/Floor")
        mesh.CreatePointsAttr([(-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(0, 0), (rx, 0), (rx, ry), (0, ry)])
        LabStage.place(mesh.GetPrim(), [0.0, 0.0, M.FLOOR_Z + 0.0005])
        mat = UsdShade.Material.Define(stage, "/World/Looks/floor")
        shader = UsdShade.Shader.Define(stage, "/World/Looks/floor/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        reader = UsdShade.Shader.Define(stage, "/World/Looks/floor/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, "/World/Looks/floor/texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tmp / "floor.png"))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        # sky: MuJoCo's skybox, rendered by MuJoCo around a point high above the scene, as the dome's texture
        Image.fromarray(self._sky()).save(tmp / "sky.png")
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(1000.0 * AMBIENT)
        dome.CreateTextureFileAttr(str(tmp / "sky.png"))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        # lights: MuJoCo's directional lights, the first with shadows
        for i in range(m.nlight):
            light = UsdLux.DistantLight.Define(stage, f"/World/Light_{i}")
            light.CreateIntensityAttr(3000.0 * LIGHT * float(m.light_diffuse[i][0]))
            light.CreateAngleAttr(0.5)
            direction = Gf.Vec3d(*(float(v) for v in m.light_dir[i]))
            up = Gf.Vec3d(0, 0, 1) if abs(direction[2]) < 0.95 else Gf.Vec3d(1, 0, 0)
            light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0), direction, up).GetInverse())
            if not m.light_castshadow[i]:
                UsdLux.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr(False)

    def _room(self, look: dict) -> None:
        """visual_rand's "look" for the "rtx" look: a plain floor, the room's light as a dome of the
        room's colour (it is also what the cameras see behind the bench), a lamp as a distant light
        with its direction, strength and colour temperature; the camera's exposure scales both."""
        stage = self.stage
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/GroundPlane")).MakeInvisible()
        floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
        floor.CreatePointsAttr([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)])
        floor.CreateFaceVertexCountsAttr([4])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        floor.CreateNormalsAttr([(0, 0, 1)] * 4)
        LabStage.place(floor.GetPrim(), [0.0, 0.0, M.FLOOR_Z + 0.0005])
        self.lab.bind(floor.GetPrim(), self.lab.material("floor", look["floor"], "fixed", roughness=0.8))
        # a camera sets its exposure on what it sees: a light table top takes it down (at the levels
        # that suit a wooden one, a white top is blown out and the labels on it are lost)
        gain = 2.0 ** look["exposure"] * min(1.0, AUTO_EXPOSURE / max(look["table"]))
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(ROOM_LIGHT * look["room_light"] * gain)
        dome.CreateColorAttr(Gf.Vec3f(*linear(look["room"])))
        lamp = UsdLux.DistantLight.Define(stage, "/World/Lamp")
        lamp.CreateIntensityAttr(LAMP * look["lamp"] * gain)
        lamp.CreateAngleAttr(3.0)  # a lamp of some size: soft shadow edges
        lamp.CreateEnableColorTemperatureAttr(True)
        lamp.CreateColorTemperatureAttr(float(look["temperature"]))
        az, el = math.radians(look["lamp_azimuth"]), math.radians(look["lamp_elevation"])
        direction = Gf.Vec3d(-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))  # the light's way
        up = Gf.Vec3d(0, 0, 1) if abs(direction[2]) < 0.95 else Gf.Vec3d(1, 0, 0)
        lamp.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0), direction, up).GetInverse())

    def _sky(self, width: int = 512, face: int = 256) -> np.ndarray:
        """MuJoCo's sky as a latitude-longitude image (row 0: straight up; columns: azimuth from
        -180 to 180 degrees about +z), from six MuJoCo renders with a 90 degree field of view."""
        m = self.m
        fovy = float(m.vis.global_.fovy)
        m.vis.global_.fovy = 90.0
        renderer, view = mujoco.Renderer(m, face, face), mujoco.MjvCamera()
        options = mujoco.MjvOption()
        options.geomgroup[:] = 0  # the sky alone
        view.lookat[:], view.distance = (0.0, 0.0, 60.0), 0.001
        faces = {}
        for key, (az, el) in {"+x": (0, 0), "+y": (90, 0), "-x": (180, 0), "-y": (-90, 0), "+z": (0, 89.999), "-z": (0, -89.999)}.items():
            view.azimuth, view.elevation = az, el
            renderer.update_scene(self.d, camera=view, scene_option=options)
            faces[key] = renderer.render().copy()
        renderer.close()
        m.vis.global_.fovy = fovy
        height = width // 2
        az = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
        el = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
        az, el = np.meshgrid(az, el)
        v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
        out = np.zeros((height, width, 3), np.uint8)
        # each face: image x to the right of the view direction, image y downward
        frames = {"+x": ((1, 0, 0), (0, -1, 0), (0, 0, 1)), "+y": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
                  "-x": ((-1, 0, 0), (0, 1, 0), (0, 0, 1)), "-y": ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
                  "+z": ((0, 0, 1), (0, -1, 0), (-1, 0, 0)), "-z": ((0, 0, -1), (0, -1, 0), (1, 0, 0))}
        major = np.argmax(np.abs(v), axis=-1)
        for key, (forward, right, up) in frames.items():
            axis = int(np.argmax(np.abs(forward)))
            mask = (major == axis) & (v @ np.array(forward, float) > 0)
            depth = v[mask] @ np.array(forward, float)
            x = (v[mask] @ np.array(right, float)) / depth
            y = (v[mask] @ np.array(up, float)) / depth
            col = np.clip(((x + 1) / 2 * face).astype(int), 0, face - 1)
            row = np.clip(((1 - y) / 2 * face).astype(int), 0, face - 1)
            out[mask] = faces[key][row, col]
        return out

    def _labels(self, m, d) -> None:
        """Each rack_label_* box of the MuJoCo model as a quad at its top face, textured with the same
        PNG (grasp_mujoco.LABEL_DIR; MuJoCo shows the image's top along the box's +y)."""
        stage = self.stage
        UsdGeom.Xform.Define(stage, "/World/Labels")
        looks = {}
        for g in range(m.ngeom):
            name = m.geom(g).name
            if not name.startswith("rack_label_"):
                continue
            text = m.material(m.geom_matid[g]).name.removeprefix("label_")
            if text not in looks:
                mat = UsdShade.Material.Define(stage, f"/World/Looks/label_{text}")
                reader = UsdShade.Shader.Define(stage, f"/World/Looks/label_{text}/st")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tex = UsdShade.Shader.Define(stage, f"/World/Looks/label_{text}/texture")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(G.LABEL_DIR / f"{text}.png"))
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                shader = UsdShade.Shader.Define(stage, f"/World/Looks/label_{text}/Shader")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
                shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                looks[text] = mat
            sx, sy, sz = (float(v) for v in m.geom_size[g])
            rot, pos = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            corners = [pos + rot @ np.array([x, y, sz]) for x, y in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy))]
            quad = UsdGeom.Mesh.Define(stage, f"/World/Labels/{name}")
            quad.CreatePointsAttr([Gf.Vec3f(*map(float, c)) for c in corners])
            quad.CreateFaceVertexCountsAttr([4])
            quad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            quad.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
            quad.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
            UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(looks[text])

    # ------------------------------------------------------------------ cameras
    def _camera(self, name: str, width: int, height: int, fovy: float, near: float, far: float):
        cam = UsdGeom.Camera.Define(self.stage, f"/World/Camera_{name}")
        h_ap = 20.955
        v_ap = h_ap * height / width
        cam.CreateHorizontalApertureAttr(h_ap)
        cam.CreateVerticalApertureAttr(v_ap)
        cam.CreateFocalLengthAttr((v_ap / 2) / math.tan(math.radians(fovy) / 2))
        cam.CreateClippingRangeAttr(Gf.Vec2f(near, far))
        op = cam.AddTransformOp()
        op.Set(Gf.Matrix4d(1.0))
        product = rep.create.render_product(str(cam.GetPath()), (width, height))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        return op, annotator

    @staticmethod
    def _aim(op, view: mujoco.MjvCamera) -> None:
        """A USD camera where a MuJoCo free camera is: at `distance` from `lookat`, world z up."""
        az, el = math.radians(view.azimuth), math.radians(view.elevation)
        forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        lookat = np.array(view.lookat, float)
        eye = lookat - view.distance * forward
        op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*lookat.tolist()), Gf.Vec3d(0, 0, 1)).GetInverse())

    def _place_robot_cameras(self) -> None:
        """v12: the head and wrist cameras where the twin's bodies carry them (rack_task.robot_mounts)."""
        for op, key in ((self.cam_scene[0], "head"), (self.cam_wrist[0], "wrist")):
            eye, axes = T.camera_world(self.d, self.mounts[key])
            pose = np.eye(4)  # a USD camera looks along its -z, y up; Gf's matrices are transposed
            pose[:3, :3], pose[:3, 3] = axes @ np.diag([1.0, -1.0, -1.0]), eye
            op.Set(Gf.Matrix4d(*pose.T.flatten().tolist()))

    def _policy_images(self) -> tuple[np.ndarray, np.ndarray]:
        """Isaac's two policy images: scene and wrist, or (v12) the head's crop and the wrist's."""
        if not self.mounts:
            return self._image(self.cam_scene[1], T.WIDTH, T.HEIGHT), self._image(self.cam_wrist[1], T.WIDTH, T.HEIGHT)
        (head_h, head_w), (wrist_h, wrist_w) = T.HEAD_CAMERA["size"], T.WRIST_CAMERA["size"]
        left, top, right, bottom = T.HEAD_CAMERA["crop"]
        head = self._image(self.cam_scene[1], head_w, head_h)[top:bottom, left:right].copy()
        return head, self._image(self.cam_wrist[1], wrist_w, wrist_h)

    @staticmethod
    def _image(annotator, width: int, height: int) -> np.ndarray:
        data = np.asarray(annotator.get_data())
        return data[..., :3].copy() if data.size else np.zeros((height, width, 3), np.uint8)

    def mujoco_views(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        """The images MuJoCo renders of the state Isaac is in."""
        return MujocoScene.views(self, q)

    def views(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        mj_scene, mj_wrist = self.mujoco_views(q)  # also aims self.hand_cam
        if self.mounts:
            self._place_robot_cameras()
        else:
            self._aim(self.cam_wrist[0], self.hand_cam)
        rep.orchestrator.step(rt_subframes=SUBFRAMES, pause_timeline=True, delta_time=0.0)
        scene, wrist = self.marked(*self._policy_images())  # v10, v13: the software's ring, as on MuJoCo's
        self.frames.append({"t": self.t, "isaac_scene": scene, "isaac_wrist": wrist, "mujoco_scene": mj_scene, "mujoco_wrist": mj_wrist,
                            "touch": self.touch(), "arm": np.array([q[n] for n in self.config["arm"]], np.float32),
                            "tube": self.d.qpos[self.obj_q:self.obj_q + 7].astype(np.float32)})
        return (scene, wrist) if self.IMAGES == "isaac" else (mj_scene, mj_wrist)

    def show(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """A recorded MuJoCo state (`qpos` of this episode's model) as RTX renders it: scene, wrist and,
        with labels, rack image (v12, the robot's own cameras: the head's crop, the wrist's, None). No physics of Isaac's own: joints and tubes are put where MuJoCo had
        them, as at the start of an episode (one physics step in between, or the renderer does not
        show the state), and the twin is put in the same state (the wrist camera follows its hand)."""
        d = self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        q = np.array([qpos[self.qadr[n]] if n in self.qadr else 0.0 for n in self.dofs])
        poses = np.array([qpos[a:a + 7] for a in self.tube_q])
        for again in (False, True):
            self.articulation.set_dof_positions(q.reshape(1, -1))
            self.articulation.set_dof_velocities(np.zeros((1, len(self.dofs))))
            self.articulation.set_dof_position_targets(q.reshape(1, -1))
            self.tubes.set_world_poses(positions=poses[:, :3], orientations=poses[:, 3:7])
            self.tubes.set_velocities(linear_velocities=np.zeros((len(self.free), 3)), angular_velocities=np.zeros((len(self.free), 3)))
            if not again:
                SimulationManager.step()
        if self.mounts:
            self._place_robot_cameras()
        else:
            joints = self.twin_robot.observe().q
            T.wrist_camera(self.hand_cam, self.kin.fk(joints)[self.config["site_link"]], np.array(self.config["site_point"]), self.wrist_shift)
            self._aim(self.cam_wrist[0], self.hand_cam)
        rep.orchestrator.step(rt_subframes=SUBFRAMES, pause_timeline=True, delta_time=0.0)
        size = T.RACK_VIEW["size"]
        return (*self._policy_images(), None if self.cam_rack is None else self._image(self.cam_rack[1], size, size))

    def rack_view(self) -> np.ndarray | None:
        """v9's third image: Isaac's render of the rack camera, made in views() with the other two."""
        if self.cam_rack is None or self.IMAGES == "mujoco":
            return MujocoScene.rack_view(self)
        size = T.RACK_VIEW["size"]
        rack = self._image(self.cam_rack[1], size, size)
        return rack if self.overlay is None else T.hole_marker.draw(rack, self.overlay["rack"], "rack")

    def overview(self) -> np.ndarray:
        h, w = T.OVERVIEW["size"]
        return self._image(self.cam_wide[1], w, h)  # rendered with the policy's images, in views()

    # ------------------------------------------------------------------ physics
    def _on_report(self, headers, points, *_):
        robot = self.robot
        for header in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1))
            hand0, hand1 = a0 in self.part_of_path, a1 in self.part_of_path
            other0, other1 = a0 in self.others, a1 in self.others
            if not (hand0 != hand1 or other0 or other1):
                continue
            force = sum(abs(float(np.array(points[k].impulse, dtype=float) @ np.array(points[k].normal, dtype=float)))
                        for k in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data))
            if hand0 != hand1:  # the hand against anything that is not the hand: the policy's touch
                self.impulse[self.part_of_path[a0 if hand0 else a1]] += force
            if other0 != other1:  # the hand or the tube against a tube that must not be touched
                tube, mover = (a0, a1) if other0 else (a1, a0)
                if (mover == self.target_path or mover in self.part_of_path) and force > 0.0:  # PhysX also reports pairs with no force
                    key = f"{mover.rsplit('/', 1)[-1]}/{self.others[tube]}"
                    robot.collisions[key] = max(robot.collisions.get(key, 0.0), force / DT)
                    robot.collision_t.setdefault(key, round(self.t, 3))

    def _mirror(self) -> None:
        """Isaac's state into the twin's MjData: joints, tubes, time."""
        d = self.d
        q = np.asarray(self.articulation.get_dof_positions().numpy()).reshape(-1)
        for n, a in self.qadr.items():
            d.qpos[a] = q[self.index[n]]
        positions, orientations = self.tubes.get_world_poses()
        positions, orientations = np.asarray(positions.numpy()), np.asarray(orientations.numpy())
        for i, a in enumerate(self.tube_q):
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = positions[i], orientations[i]
        d.time = self.t
        mujoco.mj_kinematics(self.m, d)

    def touch(self) -> np.ndarray:
        f = self.force
        return np.concatenate([(f > dex5.TAXEL_RANGE_N[0]).astype(np.float32), np.minimum(f / T.TOUCH_SCALE_N, 1.0)]).astype(np.float32)

    def step(self, cmd: dict) -> None:
        kp, kd = self.kp0.copy(), self.kd0.copy()
        for n, c in cmd.items():
            i = self.index[n]
            self.targets[i], kp[i], kd[i], self.efforts[i] = c.q, c.kp, c.kd, c.tau
        if self.gains is None or not (np.array_equal(self.gains[0], kp) and np.array_equal(self.gains[1], kd)):
            self.articulation.set_dof_gains(kp.reshape(1, -1), kd.reshape(1, -1))
            self.gains = (kp, kd)
        self.articulation.set_dof_position_targets(self.targets.reshape(1, -1))
        self.impulse[:] = 0.0
        for _ in range(self.SUBSTEPS):
            self.articulation.set_dof_efforts(self.efforts.reshape(1, -1))
            SimulationManager.step()
            self.t += DT
        self.force = self.impulse / (self.SUBSTEPS * DT)
        self._mirror()
        self.top_z = max(self.top_z, float(self.d.qpos[self.obj_q + 2]))

    def result(self) -> dict:
        return {"simulator": "isaac", "images": self.IMAGES, "look": LOOK, "torsion_patch_mm": round(1000 * self.torsion_patch, 2),
                **super().result()}

    def save_frames(self, path: Path, every: int = 5) -> None:
        """Both renderers' images of every `every`-th policy frame, and touch, arm joints and the
        tube's pose of every frame (compare_sim2sim.py reads it)."""
        f = self.frames
        np.savez_compressed(path, t=np.array([x["t"] for x in f]), every=every,
                            touch=np.stack([x["touch"] for x in f]), arm=np.stack([x["arm"] for x in f]),
                            tube=np.stack([x["tube"] for x in f]),
                            **{k: np.stack([x[k] for x in f[::every]]) for k in ("isaac_scene", "isaac_wrist", "mujoco_scene", "mujoco_wrist")})

    def close(self) -> None:
        self._subscription = None
        super().close()


class RenderedScene(IsaacScene):
    """MuJoCo's physics, Isaac's images: the episode runs in the twin as in rack_task.Scene (its
    robot, motors, contacts, touch and result), and at each image the twin's state is shown in the
    stage (IsaacScene.show, as render_isaac.py shows a recorded one) and rendered by RTX. A policy
    trained on rendered demonstrations is run in the physics they were recorded in, on the images it
    was trained on; PhysX steps only to show a state, and nothing of it reaches the episode."""

    def __init__(self, spec: dict):
        super().__init__(spec)
        self._subscription = None  # PhysX's contacts while a state is shown are not the episode's
        self.robot = self.twin_robot

    def _mirror(self) -> None:  # the twin is the episode: Isaac's state is never copied into it
        pass

    def _on_report(self, *_) -> None:
        pass

    step, touch = MujocoScene.step, MujocoScene.touch

    def views(self, q: dict) -> tuple[np.ndarray, np.ndarray]:
        mj_scene, mj_wrist = self.mujoco_views(q)
        scene, wrist, _ = self.show(self.d.qpos.copy())
        scene, wrist = self.marked(scene, wrist)  # v10, v13: the software's ring, as on MuJoCo's
        self.frames.append({"t": float(self.d.time), "isaac_scene": scene, "isaac_wrist": wrist, "mujoco_scene": mj_scene,
                            "mujoco_wrist": mj_wrist, "touch": self.touch(), "arm": np.array([q[n] for n in self.config["arm"]], np.float32),
                            "tube": self.d.qpos[self.obj_q:self.obj_q + 7].astype(np.float32)})
        return (scene, wrist) if self.IMAGES == "isaac" else (mj_scene, mj_wrist)

    def result(self) -> dict:
        return {"simulator": "mujoco", "images": self.IMAGES, "look": LOOK, **MujocoScene.result(self)}
