"""BD Vacutainer tubes and a tube rack, from one parametric description for MuJoCo and Isaac Sim.

No official CAD exists (BD publishes none; LabUtopia and AutoBio assets are non-commercial or
unlicensed), so the geometry is built from primitives with the nominal dimensions below.
Every value says where it comes from; MEASURE marks the ones to replace with caliper
measurements of real tubes and racks.

Sources:
- BD Vacutainer tube guide (BDPAS0057-2-CE, 2009) and product pages 367861, 367986, 367820:
  nominal tube sizes, draw volumes, cap colours;
- Trudnowski & Rico, Clin Chem 1974: density of whole blood 1.0506 g/mL at 37 C;
- Sarstedt block rack 93.853 (D13): 50 places (5 x 10), 180 x 96 x 45 mm, polypropylene.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BLOOD_DENSITY = 1050.6  # kg/m3, whole blood
PET_DENSITY = 1380.0  # kg/m3, generic PET
PET_IOR = 1.575  # secondary source (no primary data sheet found)


@dataclass(frozen=True)
class TubeSpec:
    name: str
    outer_diameter: float  # m, nominal (BD)
    length: float  # m, nominal tube length (BD); assumed to exclude the cap. MEASURE
    draw_volume: float  # m3 (BD)
    cap_rgba: tuple[float, float, float, float]  # BD colour code (ISO 6710 / US)
    additive: str
    cap_diameter: float  # m. MEASURE (not published)
    cap_height: float  # m. MEASURE (not published)
    wall: float = 0.0008  # m, PET wall. MEASURE
    cap_mass: float = 0.0015  # kg. MEASURE

    @property
    def inner_radius(self) -> float:
        return self.outer_diameter / 2 - self.wall

    @property
    def fill_height(self) -> float:
        return self.draw_volume / (np.pi * self.inner_radius ** 2)

    @property
    def mass(self) -> float:
        shell = np.pi * ((self.outer_diameter / 2) ** 2 - self.inner_radius ** 2) * self.length * PET_DENSITY
        return shell + self.cap_mass + self.draw_volume * BLOOD_DENSITY


TUBES = {
    "k2edta_13x75": TubeSpec("k2edta_13x75", 0.013, 0.075, 4.0e-6, (0.55, 0.35, 0.75, 1.0), "K2EDTA",
                             cap_diameter=0.0155, cap_height=0.015),  # lavender Hemogard
    "sst_13x100": TubeSpec("sst_13x100", 0.013, 0.100, 5.0e-6, (0.85, 0.68, 0.20, 1.0), "SST gel",
                           cap_diameter=0.0155, cap_height=0.015),  # gold Hemogard
    "serum_16x100": TubeSpec("serum_16x100", 0.016, 0.100, 10.0e-6, (0.80, 0.10, 0.10, 1.0), "clot activator",
                             cap_diameter=0.0185, cap_height=0.018),  # red, conventional stopper
}


@dataclass(frozen=True)
class RackSpec:
    name: str
    rows: int
    cols: int
    size: tuple[float, float, float]  # m, x (along cols) by y (along rows) by z (Sarstedt)
    hole: float  # m, square opening side. MEASURE (13 mm tubes: 14 mm assumed)
    plate: float = 0.003  # m, thickness of the top and middle plates. MEASURE
    middle_height: float = 0.022  # m, height of the middle plate above the base. MEASURE
    rgba: tuple[float, float, float, float] = (0.93, 0.93, 0.90, 1.0)  # natural PP

    @property
    def pitch(self) -> tuple[float, float]:
        """Hole spacing, spread evenly with a margin of half a pitch at the edges. MEASURE."""
        return self.size[0] / self.cols, self.size[1] / self.rows

    def hole_centers(self) -> np.ndarray:
        px, py = self.pitch
        xs = (np.arange(self.cols) - (self.cols - 1) / 2) * px
        ys = (np.arange(self.rows) - (self.rows - 1) / 2) * py
        return np.array([(x, y) for y in ys for x in xs])


RACK_D13 = RackSpec("sarstedt_93853", rows=5, cols=10, size=(0.180, 0.096, 0.045), hole=0.014)


@dataclass
class Primitive:
    """One box or cylinder, in the frame of its object. Box sizes and cylinder radius / half
    height follow MuJoCo's conventions (half sizes)."""

    name: str
    kind: str  # "box" or "cylinder"
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    material: str  # "pp", "pet", "blood", "cap"
    collide: bool = True


@dataclass
class LabObject:
    name: str
    primitives: list[Primitive] = field(default_factory=list)
    mass: float = 0.0
    fixed: bool = False


def rack(spec: RackSpec = RACK_D13, name: str = "rack") -> LabObject:
    """Base plate, four walls, and two perforated plates made of bars between the holes."""
    sx, sy, sz = (s / 2 for s in spec.size)
    t = spec.plate / 2
    obj = LabObject(name, fixed=True)
    add = obj.primitives.append
    add(Primitive(f"{name}_base", "box", (sx, sy, t), (0, 0, t), spec.rgba, "pp"))
    for side, (px, py, hx, hy) in {
        "front": (sx - t, 0, t, sy), "back": (-sx + t, 0, t, sy),
        "left": (0, sy - t, sx, t), "right": (0, -sy + t, sx, t),
    }.items():
        add(Primitive(f"{name}_wall_{side}", "box", (hx, hy, sz), (px, py, sz), spec.rgba, "pp"))
    pitch_x, pitch_y = spec.pitch
    for level, z in (("top", 2 * sz - t), ("middle", spec.middle_height)):
        # Bars along x between hole rows, bars along y between hole columns: square holes.
        ys = (np.arange(spec.rows + 1) - spec.rows / 2) * pitch_y
        for i, y in enumerate(ys):
            width = (pitch_y - spec.hole) / 2 if 0 < i < spec.rows else (pitch_y - spec.hole) / 2 + 0.0005
            add(Primitive(f"{name}_{level}_rowbar_{i}", "box", (sx, width, t), (0, y, z), spec.rgba, "pp"))
        xs = (np.arange(spec.cols + 1) - spec.cols / 2) * pitch_x
        for j, x in enumerate(xs):
            width = (pitch_x - spec.hole) / 2
            add(Primitive(f"{name}_{level}_colbar_{j}", "box", (width, sy, t), (x, 0, z), spec.rgba, "pp"))
    return obj


def tube(spec: TubeSpec, name: str) -> LabObject:
    """Tube body (PET), blood column inside, cap. Origin at the bottom of the tube."""
    r, h = spec.outer_diameter / 2, spec.length / 2
    obj = LabObject(name, mass=spec.mass)
    obj.primitives.append(Primitive(f"{name}_body", "cylinder", (r, h), (0, 0, h), (0.85, 0.9, 0.95, 0.35), "pet"))
    fill = min(spec.fill_height, spec.length - 0.005) / 2
    obj.primitives.append(Primitive(f"{name}_blood", "cylinder", (spec.inner_radius, fill), (0, 0, spec.wall + fill),
                                    (0.45, 0.03, 0.05, 1.0), "blood", collide=False))
    cr, ch = spec.cap_diameter / 2, spec.cap_height / 2
    obj.primitives.append(Primitive(f"{name}_cap", "cylinder", (cr, ch), (0, 0, spec.length - 0.004 + ch), spec.cap_rgba, "cap"))
    return obj


def rack_with_tubes(layout: dict[tuple[int, int], str], spec: RackSpec = RACK_D13) -> tuple[LabObject, list[tuple[LabObject, np.ndarray]]]:
    """The rack and the tubes standing in it: `layout` maps (row, col) to a key of TUBES.
    Returns the rack and, for each tube, its object and position relative to the rack origin."""
    centers = spec.hole_centers()
    tubes = []
    for (row, col), kind in sorted(layout.items()):
        x, y = centers[row * spec.cols + col]
        tubes.append((tube(TUBES[kind], f"tube_{row}_{col}"), np.array([x, y, spec.plate])))
    return rack(spec), tubes


# ------------------------------------------------------------------ MuJoCo
FRICTION = {"pp": (0.4, 0.005, 0.0001), "pet": (0.5, 0.005, 0.0001), "cap": (0.9, 0.01, 0.0001)}  # MEASURE


def add_mujoco(spec, obj: LabObject, pos, group: int = 1) -> None:
    """Adds a lab object to a MuJoCo spec: a free body (or a fixed one) with its primitives."""
    import mujoco

    body = spec.worldbody.add_body(name=obj.name, pos=list(pos))
    if not obj.fixed:
        body.add_freejoint(name=f"{obj.name}_free")
    collide_mass = sum(1 for p in obj.primitives if p.collide)
    for p in obj.primitives:
        kind = mujoco.mjtGeom.mjGEOM_BOX if p.kind == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        size = list(p.size) + [0.0] * (3 - len(p.size))
        geom = body.add_geom(name=p.name, type=kind, size=size, pos=list(p.pos), rgba=list(p.rgba), group=group)
        if p.collide:
            geom.friction = list(FRICTION.get(p.material, (0.5, 0.005, 0.0001)))
            geom.condim = 4
            if not obj.fixed:
                geom.mass = obj.mass / collide_mass
        else:
            geom.contype = geom.conaffinity = 0
            geom.mass = 0.0


def as_dict(objects: list[tuple[LabObject, np.ndarray]]) -> list[dict]:
    """JSON-ready description of placed objects, for the Isaac Sim scene builder."""
    out = []
    for obj, pos in objects:
        out.append({"name": obj.name, "fixed": obj.fixed, "mass": obj.mass, "pos": [float(v) for v in pos],
                    "primitives": [{"name": p.name, "kind": p.kind, "size": list(p.size), "pos": list(p.pos),
                                    "rgba": list(p.rgba), "material": p.material, "collide": p.collide}
                                   for p in obj.primitives]})
    return out


def demo_layout() -> dict[tuple[int, int], str]:
    """17 tubes in the D13 rack: lavender K2EDTA on the left half, gold SST on the right."""
    return {(r, c): ("k2edta_13x75" if c < 5 else "sst_13x100")
            for r in range(RACK_D13.rows) for c in range(RACK_D13.cols) if (r + c) % 3 == 0}
