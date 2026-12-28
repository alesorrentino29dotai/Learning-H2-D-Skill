"""Builds the lab objects of `sim/labware.py` (exported as JSON) in a USD stage, for Isaac Sim.

Shared by lab_scene.py and replay.py. Materials:
- tube: PET with NVIDIA's OmniGlass MDL, index of refraction 1.575 (secondary source), as a
  thin-walled surface: the 0.8 mm wall barely bends light, and a thin-walled glass shows the
  liquid inside without nesting two refracting volumes, which RTX handles poorly;
- blood: dark red, opaque, glossy, its level set by the tube's volume;
- cap: the BD colour; rack: natural polypropylene, matte off-white.
"""

import math

import omni.replicator.core as rep
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

FRICTION = {"pp": 0.4, "pet": 0.5, "cap": 0.9}  # MEASURE, as in labware.FRICTION
ROUGHNESS = {"pp": 0.75, "cap": 0.45, "blood": 0.15}


def linear(rgb) -> tuple[float, ...]:
    """A display (sRGB) colour as linear light: USD's colour inputs are linear, the labware's and
    MuJoCo's colours are display values (put in unchanged they render pale)."""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (float(v) for v in rgb[:3]))


class LabStage:
    def __init__(self, stage, pet_ior: float):
        self.stage = stage
        self.pet_ior = pet_ior
        self.materials: dict[str, UsdShade.Material] = {}

    def lights(self, dome: float = 350.0, sun: float = 900.0) -> None:
        UsdLux.DomeLight.Define(self.stage, "/World/Dome").CreateIntensityAttr(dome)
        light = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        light.CreateIntensityAttr(sun)
        UsdGeom.XformCommonAPI(light.GetPrim()).SetRotate(Gf.Vec3f(-50.0, 20.0, 0.0))

    def material(self, key: str, rgba, kind: str, friction: float | None = None, roughness: float | None = None) -> UsdShade.Material:
        path = f"/World/Looks/{key}"
        if path in self.materials:
            return self.materials[path]
        mat = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
        if kind == "pet":
            shader.SetSourceAsset("OmniGlass.mdl", "mdl")
            shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.98, 1.0))
            shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(float(self.pet_ior))
            shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
            shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
            for output in ("Surface", "Volume", "Displacement"):
                getattr(mat, f"Create{output}Output")("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        else:
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear(rgba)))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(ROUGHNESS.get(kind, 0.5) if roughness is None else roughness)
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        friction = FRICTION.get(kind) if friction is None else friction
        if friction is not None:
            physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            physics.CreateStaticFrictionAttr(friction)
            physics.CreateDynamicFrictionAttr(friction)
        self.materials[path] = mat
        return mat

    def bind(self, prim, mat) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    @staticmethod
    def place(prim, pos, scale=None) -> None:
        api = UsdGeom.XformCommonAPI(prim)
        api.SetTranslate(Gf.Vec3d(*pos))
        if scale is not None:
            api.SetScale(Gf.Vec3f(*scale))

    def table(self, table: dict) -> None:
        top = UsdGeom.Cube.Define(self.stage, "/World/Table")
        top.CreateSizeAttr(1.0)
        self.place(top.GetPrim(), table["center"], [2 * h for h in table["half_size"]])
        UsdPhysics.CollisionAPI.Apply(top.GetPrim())
        self.bind(top.GetPrim(), self.material("wood", (0.62, 0.46, 0.30), "wood", friction=1.0))

    def objects(self, objects: list[dict]) -> list[str]:
        """Adds the objects under /World/Lab; returns the names of the free (dynamic) ones."""
        free = []
        for obj in objects:
            root = UsdGeom.Xform.Define(self.stage, f"/World/Lab/{obj['name']}")
            self.place(root.GetPrim(), obj["pos"])
            if not obj["fixed"]:
                UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
                mass.CreateMassAttr(obj["mass"])
                mass.CreateCenterOfMassAttr(Gf.Vec3f(*obj["com"]))
                free.append(obj["name"])
            for p in obj["primitives"]:
                path = f"{root.GetPath()}/{p['name']}"
                if p["kind"] == "box":
                    geom = UsdGeom.Cube.Define(self.stage, path)
                    geom.CreateSizeAttr(1.0)
                    self.place(geom.GetPrim(), p["pos"], [2 * s for s in p["size"]])
                elif p["kind"] == "sphere":
                    geom = UsdGeom.Sphere.Define(self.stage, path)
                    geom.CreateRadiusAttr(p["size"][0])
                    self.place(geom.GetPrim(), p["pos"])
                else:  # a cylinder, or a capsule: its height is that of the straight part, as MuJoCo's
                    geom = (UsdGeom.Capsule if p["kind"] == "capsule" else UsdGeom.Cylinder).Define(self.stage, path)
                    geom.CreateAxisAttr("Z")
                    geom.CreateRadiusAttr(p["size"][0])
                    geom.CreateHeightAttr(2 * p["size"][1])
                    self.place(geom.GetPrim(), p["pos"])
                if p["collide"]:
                    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
                key = p["material"]
                if key == "cap":  # one material per cap colour; USD names allow no dots
                    key = "cap_" + "".join(f"{round(c * 255):02x}" for c in p["rgba"][:3])
                self.bind(geom.GetPrim(), self.material(key, p["rgba"], p["material"]))
        return free

    def camera(self, name: str, spec: dict, width: int, height: int):
        """A camera from `position` to `lookat` with vertical field of view `fovy`; returns its RGB annotator."""
        cam = UsdGeom.Camera.Define(self.stage, f"/World/Camera_{name}")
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
