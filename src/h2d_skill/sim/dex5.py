"""Unitree Dex5-1 hand: mounting, actuation and tactile sensors.

From Unitree (unitree_ros `dexterous_hand_description/dex5_1`, product page of the Dex5-1 /
Dex5-1P, checked 2026-12-12): link geometry, masses and inertias, joint ranges, the 0.93 Nm
torque limit, 20 joints of which 16 are driven, and the layout of the 94 pressure sensors of
the Dex5-1P (palm 2x5; pad and tip of each of the five fingers 2x3; root of four fingers
2x3) with their 10 g .. 2500 g range.

Not published by Unitree, so ASSUMED here and marked as such:
- which joint is coupled and with what ratio ("knuckle 3 coupled to joint 2"): the distal
  joint of the four fingers follows the middle one, in proportion to their ranges;
- PD gains (the Dex3 values of Unitree's SDK examples), joint damping, armature and friction;
- the mount on the H2-D wrist (no Unitree model pairs a Dex5 with an H2-D);
- where exactly each sensor sits on its link, and how the 94 values map onto the SDK message.
The right-hand URDF gives a torque limit of 0 for fingers 2-5: the left hand's 0.93 Nm is used.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

SIDES = ("left", "right")
ASSET_DIR = Path(__file__).parent / "assets" / "dex5_1"
URDF = {side: ASSET_DIR / f"Dex5-URDF-{side[0].upper()}" / f"Dex5-URDF-{side[0].upper()}.urdf" for side in SIDES}

FINGERS = ("thumb", "index", "middle", "ring", "little")  # digits 1..5 of the URDF names
TORQUE_LIMIT = 0.93  # Nm, URDF
PD_GAINS = (1.5, 0.1)  # ASSUMED: kp, kd of Unitree's Dex3 SDK example
WRIST_OFFSET = (0.054425, 0.0, 0.0)  # ASSUMED: the Dex1 flange of the H2-D URDF
# Centre of a can-sized object held in a power grasp, in the frame of the hand base:
# x toward the thumb side, y along the fingers, z out of the palm (sign applied per hand).
# Found by a sweep of scripted grasps of the 44 mm can (see tests/test_dex5.py).
GRASP_POINT = (-0.030, 0.060, 0.030)
# Centre of a 13 mm blood collection tube wrapped by the curled fingers: further out of the
# palm than the can. Found by a sweep of scripted picks of a loose 13x75 tube held 45 mm above
# the table; lifts it with the tube placed up to 5 mm off in x and y (9 of 9 placements).
# The site is `<side>_grasp_tube`.
TUBE_GRASP_POINT = (-0.030, 0.060, 0.045)

# Dex5-1P pressure sensors: (region, rows along the finger, columns across it).
TAXEL_RANGE_N = (0.098, 24.5)  # 10 g .. 2500 g
TAXEL_HALF_DEPTH = 0.006  # m, half thickness of the sensing volume around the surface


@dataclass(frozen=True)
class Layout:
    """Joint and body names of one hand, as loaded with the `<side>_hand_` prefix."""

    side: str
    prefix: str
    base: str
    joints: tuple[str, ...]  # all 20, URDF order
    driven: tuple[str, ...]  # 16
    coupled: tuple[tuple[str, str, float], ...]  # (follower, leader, ratio)
    palm_sign: float  # +1 if the palm faces +z of the base frame


def _link(side: str, digit: int, segment: int) -> str:
    return f"Link_{digit}{segment}{side[0].upper()}"


@lru_cache(maxsize=None)
def _hand_model(side: str) -> mujoco.MjModel:
    from h2d_skill.sim.model import _load_urdf

    return _load_urdf(URDF[side]).compile()


@lru_cache(maxsize=None)
def layout(side: str) -> Layout:
    m = _hand_model(side)
    prefix = f"{side}_hand_"
    joints = [m.joint(i).name for i in range(m.njnt)]
    by_body = {m.body(m.jnt_bodyid[i]).name: joints[i] for i in range(m.njnt)}
    coupled, driven = [], list(joints)
    for digit in range(2, 6):
        follower, leader = by_body[_link(side, digit, 4)], by_body[_link(side, digit, 3)]
        ratio = float(m.joint(follower).range[1] / m.joint(leader).range[1])
        coupled.append((prefix + follower, prefix + leader, ratio))
        driven.remove(follower)
    # Flexing the index moves its tip toward the palm side.
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tip = m.body(_link(side, 2, 4)).id
    rest = d.xpos[tip].copy()
    d.qpos[m.joint(by_body[_link(side, 2, 2)]).qposadr[0]] = 0.3
    mujoco.mj_forward(m, d)
    palm_sign = float(np.sign((d.xpos[tip] - rest)[2]))
    return Layout(side, prefix, prefix + m.body(1).name, tuple(prefix + j for j in joints),
                  tuple(prefix + j for j in driven), tuple(coupled), palm_sign)


def mount_quat(side: str) -> list[float]:
    """Hand base -> wrist: fingers forward (+x), thumb up (+z), palm facing the other hand."""
    sigma = layout(side).palm_sign
    inward = 1.0 if side == "right" else -1.0
    rot = np.zeros((3, 3))
    rot[:, 1] = (1.0, 0.0, 0.0)  # fingers (hand +y) point forward
    rot[:, 2] = (0.0, sigma * inward, 0.0)  # hand +z
    rot[:, 0] = np.cross(rot[:, 1], rot[:, 2])  # thumb side
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat.tolist()


def attach(spec: mujoco.MjSpec, side: str) -> None:
    from h2d_skill.sim.model import _load_urdf

    frame = spec.body(f"{side}_wrist_yaw_link").add_frame(pos=list(WRIST_OFFSET), quat=mount_quat(side))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec.attach(_load_urdf(URDF[side]), frame=frame, prefix=layout(side).prefix, suffix="")


# ------------------------------------------------------------------ tactile
@dataclass(frozen=True)
class Taxel:
    name: str
    body: str  # unprefixed link name
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    size: tuple[float, float, float]


def _body_vertices(m: mujoco.MjModel, body: int) -> np.ndarray:
    """Mesh vertices of a link, in the frame of its body."""
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            verts = m.mesh_vert[m.mesh_vertadr[mesh]: m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            return verts @ rot.reshape(3, 3).T + m.geom_pos[g]
    raise ValueError(f"no mesh on body {m.body(body).name}")


def _grid(name, body_name, verts, along, normal, rows, cols, keep=(0.12, 0.92)) -> list[Taxel]:
    """`rows` x `cols` sensing boxes on the surface of a link that faces `normal`."""
    along = along / np.linalg.norm(along)
    normal = normal - (normal @ along) * along
    normal /= np.linalg.norm(normal)
    across = np.cross(normal, along)
    a, c, n = verts @ along, verts @ across, verts @ normal
    a0, a1 = np.quantile(a, 0.02), np.quantile(a, 0.98)
    a_lo, a_hi = a0 + keep[0] * (a1 - a0), a0 + keep[1] * (a1 - a0)
    c0, c1 = np.quantile(c, 0.02), np.quantile(c, 0.98)
    c_lo, c_hi = c0 + 0.1 * (c1 - c0), c0 + 0.9 * (c1 - c0)
    da, dc = (a_hi - a_lo) / rows, (c_hi - c_lo) / cols
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.stack([along, across, normal], axis=1).reshape(-1))
    taxels = []
    for i in range(rows):
        for j in range(cols):
            ac, cc = a_lo + (i + 0.5) * da, c_lo + (j + 0.5) * dc
            inside = (np.abs(a - ac) <= da / 2) & (np.abs(c - cc) <= dc / 2)
            height = n[inside].max() if inside.any() else n.max()
            pos = ac * along + cc * across + height * normal
            taxels.append(Taxel(f"{name}_{i}{j}", body_name, tuple(pos), tuple(quat), (da / 2, dc / 2, TAXEL_HALF_DEPTH)))
    return taxels


@lru_cache(maxsize=None)
def taxels(side: str) -> tuple[Taxel, ...]:
    """The 94 pressure sensors of one hand, in a fixed order: palm, then per finger tip, pad, root."""
    m = _hand_model(side)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sign = layout(side).palm_sign
    out: list[Taxel] = []

    base = m.body(1)
    middle_root = d.xpos[m.body(_link(side, 3, 1)).id] - d.xpos[base.id]
    # Palm: 2 rows along the fingers, 5 columns across (the 2x5 of the data sheet).
    out += _grid("palm", base.name, _body_vertices(m, base.id), middle_root, np.array([0.0, 0.0, sign]), 2, 5, keep=(0.3, 0.9))

    for digit, finger in enumerate(FINGERS, start=1):
        regions = [("tip", 4), ("pad", 3)] + ([("root", 2)] if digit > 1 else [])
        for region, segment in regions:
            body = m.body(_link(side, digit, segment))
            verts = _body_vertices(m, body.id)
            child = [b for b in range(m.nbody) if m.body_parentid[b] == body.id]
            along = m.body_pos[child[0]] if child else verts.mean(axis=0)
            axis = m.jnt_axis[m.body_jntadr[body.id]]
            along = along - (along @ axis) * axis
            palmar = np.cross(axis, along)  # where the link goes when its own joint flexes
            out += _grid(f"{finger}_{region}", body.name, verts, along, palmar, 3, 2)
    assert len(out) == 94, len(out)
    return tuple(out)


def add_tactile(spec: mujoco.MjSpec, side: str) -> None:
    prefix = layout(side).prefix
    for t in taxels(side):
        site = f"{prefix}taxel_{t.name}"
        spec.body(prefix + t.body).add_site(
            name=site, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(t.pos), quat=list(t.quat), size=list(t.size),
            rgba=[0.1, 0.8, 0.9, 0.35], group=5,
        )
        spec.add_sensor(name=site, type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)


def add_coupling(spec: mujoco.MjSpec, side: str) -> None:
    for follower, leader, ratio in layout(side).coupled:
        eq = spec.add_equality(name=f"{follower}_coupling", type=mujoco.mjtEq.mjEQ_JOINT,
                               objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=follower, name2=leader)
        eq.data[0], eq.data[1] = 0.0, ratio


def add_grasp_site(spec: mujoco.MjSpec, side: str) -> None:
    lay = layout(side)
    x, y, z = GRASP_POINT
    # Site axes like the wrist's (x forward, y left, z up), so that IK keeps the hand level.
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.array(mount_quat(side)))
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.reshape(3, 3).T.reshape(-1))
    for name, (x, y, z) in ((f"{side}_grasp", (x, y, z)), (f"{side}_grasp_tube", TUBE_GRASP_POINT)):
        spec.body(lay.base).add_site(
            name=name, pos=[x, y, lay.palm_sign * z], quat=quat.tolist(), size=[0.005, 0, 0], rgba=[0, 0, 0, 0])


class Tactile:
    """Reads the pressure sensors of one hand from a compiled model."""

    def __init__(self, model: mujoco.MjModel, side: str):
        prefix = layout(side).prefix
        self.names = [t.name for t in taxels(side)]
        self._adr = np.array([model.sensor(f"{prefix}taxel_{n}").adr[0] for n in self.names])

    def forces(self, data: mujoco.MjData, raw: bool = False) -> np.ndarray:
        """Normal force on each of the 94 sensors, in newtons. Unless `raw`, values below the
        10 g threshold read 0 and values saturate at 2500 g, like the real sensor's range."""
        f = data.sensordata[self._adr].copy()
        if raw:
            return f
        f[f < TAXEL_RANGE_N[0]] = 0.0
        return np.minimum(f, TAXEL_RANGE_N[1])

    def by_region(self, data: mujoco.MjData) -> dict[str, float]:
        """Total force per region (`palm`, `index_tip`, ...), in newtons."""
        out: dict[str, float] = {}
        for name, value in zip(self.names, self.forces(data)):
            region = name.rsplit("_", 1)[0]
            out[region] = out.get(region, 0.0) + float(value)
        return out


def posture(side: str, thumb=(0.0, 0.0, 0.0, 0.0), spread=0.0, flex=(0.0, 0.0)) -> dict[str, float]:
    """Joint targets of the 16 driven joints from a few numbers, for scripted grasps.
    `thumb`: yaw, roll, pitch, tip pitch. `spread`: abduction of the four fingers.
    `flex`: root and middle flexion of the four fingers (the tip follows the middle one)."""
    m = _hand_model(side)
    lay = layout(side)
    values = [*thumb] + [v for _ in range(4) for v in (spread, *flex)]
    out = {}
    for name, value in zip(lay.driven, values):
        low, high = m.joint(name.removeprefix(lay.prefix)).range
        # The left thumb roll has a mirrored range: same magnitude, other sign.
        signed = -value if (high <= 0 < -low) else value
        out[name] = float(np.clip(signed, low, high))
    return out


# Power grasp of a can-sized cylinder, found by the same sweep: thumb yaw, roll, pitch, tip
# pitch, then finger abduction and root / middle flexion.
POWER_GRASP = {"thumb": (0.3, 1.4, 0.8, 0.8), "spread": 0.0, "flex": (1.1, 1.1)}
TUBE_GRASP = {"thumb": (0.3, 1.4, 0.8, 0.8), "spread": 0.0, "flex": (1.5, 1.5)}  # fingers wrap a 13 mm tube
GRASPS = {"power": POWER_GRASP, "tube": TUBE_GRASP}


def open_hand(side: str, grasp: str = "power") -> dict[str, float]:
    """Hand open, thumb already turned toward the palm (its yaw is not reversed while grasping)."""
    return posture(side, thumb=(GRASPS[grasp]["thumb"][0], 0.0, 0.0, 0.0))


def closed_hand(side: str, grasp: str = "power") -> dict[str, float]:
    return posture(side, **GRASPS[grasp])


# Precision pinch of a tube's cap between the thumb and index tips, the hand over the tube
# with its palm down; middle, ring and little fingers stay straight, flat above the tubes
# around it. Found by a sweep of thumb / index postures and hand headings against a D13 rack
# full of 13x100 tubes (isaac/README.md). Palm flat, palm and thumb are at the caps' height
# up to 8 columns behind the fingers; turned by PINCH_ROLL about the pinch axis (the held tube
# hangs from that axis and does not notice) they rise above them: 11 holes must be free
# around the tube for 2 mm of clearance at rest, whatever the other tubes are, 13 for the
# thumb not to graze tall ones while the hand comes down and closes (PINCH_FREE). Right hand
# only.
PINCH = {"thumb": (0.68, 0.3, 0.8, 0.6), "index": (0.8, 0.9)}  # closed: the tips meet
PINCH_FROM = {"thumb": (0.68, 0.3, 0.0, 0.0), "index": (0.2, 0.0)}  # closure 0 of the path
PINCH_OPEN = 0.56  # closure of the open hand: 22 mm between the tips
PINCH_DIGITS = 2  # thumb against the index (2) or the index and middle (3)
PINCH_POINT = (0.0234, 0.1123, 0.0468)  # between the tips when 15.5 mm apart (Hemogard cap), base frame
PINCH_AXIS = (-0.84, 0.54, -0.01)  # from the thumb's tip to the index's, base frame
PINCH_ROLL = -35.0  # deg, about the pinch axis from palm flat; IK reaches every hole of the rack at -30..-40
# Holes that must be free, as (column, row) from the tube's, fingers toward +column.
PINCH_FREE = ((-3, 1), (-2, 0), (-2, 1), (-1, -1), (-1, 0), (-1, 1), (-1, 2), (0, -1), (0, 1), (1, -1), (1, 0),
              (2, -1), (2, 0))


def pinch_hand(side: str, closure: float) -> dict[str, float]:
    """Joint targets along the pinch's path: 0 thumb and index stretched, 1 tips together."""
    if side != "right":
        raise ValueError("the pinch is defined for the right hand")
    a = posture(side, thumb=PINCH_FROM["thumb"], flex=PINCH_FROM["index"])
    b = posture(side, thumb=PINCH["thumb"], flex=PINCH["index"])
    out = {}
    for n in a:
        digit = int(n.rsplit("_", 1)[-1][0])
        out[n] = 0.0 if digit > PINCH_DIGITS else a[n] + closure * (b[n] - a[n])
    return out
