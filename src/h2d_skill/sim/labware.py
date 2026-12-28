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

    def fill_height(self, volume: float | None = None) -> float:
        """Height of the liquid column for `volume` (default: the nominal draw volume)."""
        return (self.draw_volume if volume is None else volume) / (np.pi * self.inner_radius ** 2)

    @property
    def empty_mass(self) -> float:
        shell = np.pi * ((self.outer_diameter / 2) ** 2 - self.inner_radius ** 2) * self.length * PET_DENSITY
        return shell + self.cap_mass

    @property
    def mass(self) -> float:
        """Mass of a tube filled to its nominal draw volume."""
        return self.empty_mass + self.draw_volume * BLOOD_DENSITY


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
    """One box, cylinder, capsule or sphere, in the frame of its object. Box sizes, cylinder and
    capsule radius / half height (a capsule's: of its straight part) and sphere radius follow
    MuJoCo's conventions (half sizes)."""

    name: str
    kind: str  # "box", "cylinder", "capsule" or "sphere"
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    material: str  # "pp", "pet", "blood", "cap"
    collide: bool = True
    mass: float | None = None  # kg; None: share of the object's remaining mass, if it collides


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


def seated(bottom, axis, hole_xy, base_z: float, diameter: float, spec: RackSpec = RACK_D13,
           tol: float = 0.0003) -> dict:
    """Whether a tube stands in a rack hole: its bottom on the base, its axis inside the square
    hole at the middle and at the top plate. The play (0.5 mm a side for 13 mm tubes in 14 mm
    holes, at two plates 2 cm apart) lets a seated tube lean about 1 degree and its bottom sit
    up to about 1.5 mm from the hole's centre: the bottom's distance alone does not tell.
    `tol`: contact penetration of the simulators."""
    bottom, axis, hole_xy = np.asarray(bottom, float), np.asarray(axis, float), np.asarray(hole_xy, float)
    play = (spec.hole - diameter) / 2 + tol
    rack_z = base_z - spec.plate
    offsets = []
    for z in (rack_z + spec.middle_height, rack_z + spec.size[2] - spec.plate / 2):
        p = bottom + axis * (z - bottom[2]) / axis[2]
        offsets.append(float(np.max(np.abs(p[:2] - hole_xy))))
    above = float(bottom[2] - base_z)
    return {"in_hole": bool(above < 0.005 and max(offsets) <= play), "axis_offset_mm": round(1000 * max(offsets), 2),
            "tilt_deg": round(float(np.degrees(np.arccos(min(1.0, abs(axis[2]))))), 2)}


LIQUID_GAP = 0.0002  # m, between the liquid and the inner wall, so that the two surfaces never coincide


def tube(spec: TubeSpec, name: str, volume: float | None = None, round_bottom: bool = False) -> LabObject:
    """Tube body (PET), blood column inside, cap. Origin at the bottom of the tube.

    `volume` is the liquid volume in m3 (default: the nominal draw volume). The liquid carries
    its own mass, so the centre of mass moves with the fill (up, toward the cap, as it empties).
    `round_bottom`: the body ends in a half sphere of the tube's radius, as a Vacutainer's does
    (MEASURE its exact shape), instead of flat: a capsule, its upper end inside the cap. A flat
    end has to meet a 14 mm hole within the 0.5 mm of play; a round one is led in by the rim."""
    volume = spec.draw_volume if volume is None else volume
    r, h = spec.outer_diameter / 2, spec.length / 2
    liquid = volume * BLOOD_DENSITY
    obj = LabObject(name, mass=spec.empty_mass + liquid)
    body = ("capsule", (r, h - r)) if round_bottom else ("cylinder", (r, h))
    obj.primitives.append(Primitive(f"{name}_body", body[0], body[1], (0, 0, h), (0.85, 0.9, 0.95, 0.35), "pet"))
    fill = min(spec.fill_height(volume), spec.length - 0.005) / 2
    blood, ri = (0.45, 0.03, 0.05, 1.0), spec.inner_radius - LIQUID_GAP
    if fill > 0 and not round_bottom:
        obj.primitives.append(Primitive(f"{name}_blood", "cylinder", (ri, fill), (0, 0, spec.wall + fill), blood, "blood",
                                        collide=False, mass=liquid))
    elif fill > 0:
        # the column from the half sphere's centre up (it keeps the liquid's mass) and a ball below it;
        # the level is that of the flat tube: the half sphere holds 0.2 mL less than a flat end, not modelled
        half = max(spec.wall + 2 * fill - r, 0.001) / 2
        obj.primitives.append(Primitive(f"{name}_blood", "cylinder", (ri, half), (0, 0, r + half), blood, "blood",
                                        collide=False, mass=liquid))
        obj.primitives.append(Primitive(f"{name}_blood_bottom", "sphere", (ri,), (0, 0, r), blood, "blood", collide=False))
    cr, ch = spec.cap_diameter / 2, spec.cap_height / 2
    obj.primitives.append(Primitive(f"{name}_cap", "cylinder", (cr, ch), (0, 0, spec.length - 0.004 + ch), spec.cap_rgba, "cap"))
    return obj


FILL_RANGE = (0.2, 1.0)  # fraction of the nominal draw volume, for random fills


def rack_with_tubes(layout: dict[tuple[int, int], str], spec: RackSpec = RACK_D13, seed: int | None = None,
                    round_bottom: bool = False) -> tuple[LabObject, list[tuple[LabObject, np.ndarray]]]:
    """The rack and the tubes standing in it: `layout` maps (row, col) to a key of TUBES.
    With a `seed`, each tube holds a random volume, uniform in FILL_RANGE of its draw volume
    (under-filled tubes are common); without, every tube holds its nominal volume.
    Returns the rack and, for each tube, its object and position relative to the rack origin."""
    rng = None if seed is None else np.random.default_rng(seed)
    centers = spec.hole_centers()
    tubes = []
    for (row, col), kind in sorted(layout.items()):
        x, y = centers[row * spec.cols + col]
        t = TUBES[kind]
        volume = None if rng is None else t.draw_volume * rng.uniform(*FILL_RANGE)
        tubes.append((tube(t, f"tube_{row}_{col}", volume, round_bottom), np.array([x, y, spec.plate])))
    return rack(spec), tubes


# ------------------------------------------------------------------ MuJoCo
FRICTION = {"pp": (0.4, 0.005, 0.0001), "pet": (0.5, 0.005, 0.0001), "cap": (0.9, 0.01, 0.0001)}  # MEASURE


def add_mujoco(spec, obj: LabObject, pos, group: int = 1) -> None:
    """Adds a lab object to a MuJoCo spec: a free body (or a fixed one) with its primitives."""
    import mujoco

    body = spec.worldbody.add_body(name=obj.name, pos=list(pos))
    if not obj.fixed:
        body.add_freejoint(name=f"{obj.name}_free")
    fixed_mass = sum(p.mass for p in obj.primitives if p.mass is not None)
    shared = sum(1 for p in obj.primitives if p.collide and p.mass is None)
    for p in obj.primitives:
        kind = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}[p.kind]
        size = list(p.size) + [0.0] * (3 - len(p.size))
        geom = body.add_geom(name=p.name, type=kind, size=size, pos=list(p.pos), rgba=list(p.rgba), group=group)
        if p.collide:
            geom.friction = list(FRICTION.get(p.material, (0.5, 0.005, 0.0001)))
            geom.condim = 4
        else:
            geom.contype = geom.conaffinity = 0
        if obj.fixed:
            continue
        if p.mass is not None:
            geom.mass = p.mass
        else:
            geom.mass = (obj.mass - fixed_mass) / shared if p.collide else 0.0


def center_of_mass(obj: LabObject) -> list[float]:
    """Centre of mass in the object's frame, with the same mass split as add_mujoco."""
    fixed_mass = sum(p.mass for p in obj.primitives if p.mass is not None)
    shared = [p for p in obj.primitives if p.collide and p.mass is None]
    weights = [(p.mass, p.pos) for p in obj.primitives if p.mass is not None]
    weights += [((obj.mass - fixed_mass) / len(shared), p.pos) for p in shared]
    total = sum(w for w, _ in weights)
    return (sum(w * np.asarray(pos) for w, pos in weights) / total).tolist() if total else [0.0, 0.0, 0.0]


def as_dict(objects: list[tuple[LabObject, np.ndarray]]) -> list[dict]:
    """JSON-ready description of placed objects, for the Isaac Sim scene builder."""
    out = []
    for obj, pos in objects:
        out.append({"name": obj.name, "fixed": obj.fixed, "mass": obj.mass, "pos": [float(v) for v in pos],
                    "com": center_of_mass(obj),
                    "primitives": [{"name": p.name, "kind": p.kind, "size": list(p.size), "pos": list(p.pos),
                                    "rgba": list(p.rgba), "material": p.material, "collide": p.collide}
                                   for p in obj.primitives]})
    return out


def demo_layout() -> dict[tuple[int, int], str]:
    """17 tubes in the D13 rack: lavender K2EDTA on the left half, gold SST on the right."""
    return {(r, c): ("k2edta_13x75" if c < 5 else "sst_13x100")
            for r in range(RACK_D13.rows) for c in range(RACK_D13.cols) if (r + c) % 3 == 0}
