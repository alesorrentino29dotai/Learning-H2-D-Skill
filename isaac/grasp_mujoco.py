"""Closed-loop grasp (grasp_control.py) in MuJoCo; grasp_isaac.py runs the same in Isaac Sim.

    uv run python isaac/grasp_mujoco.py isaac/build/grasp_tube tube
    uv run python isaac/grasp_mujoco.py isaac/build/grasp_can can
    uv run python isaac/grasp_mujoco.py isaac/build/grasp_rack rack   # from a rack hole to another

Scenes `tube` and `can`: as record_reference.py, the object standing on the table. Scene
`rack`: the D13 rack full of tubes but for the 8 holes around the 13x100 SST tube to take,
hole (2, 6), and around the hole to put it in, (2, 2), that the thumb-index pinch from
above needs (dex5.PINCH_FREE); contacts of the hand or the tube with any other tube are
recorded (`touched_others`).

Same scenes as record_reference.py. Writes:
- `scene.json`: the scene, for grasp_isaac.py to build the same one;
- `log.json`: the controller's log per control period (phase, grasp point error, tactile
  force per finger, closure per finger) and the object's pose;
- `mujoco.mp4`: the run.
Prints one JSON line starting with RESULT.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio
import mujoco
import numpy as np
from record_reference import OBJECTS, SEED, SIDE, build, camera_position

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M
from h2d_skill.sim.grasp_control import GraspController
from h2d_skill.sim.lowcmd_mujoco import MujocoRobot

URDF = Path(__file__).parent / "build" / "h2d_dex5" / "h2d_dex5.urdf"
MAX_TIME = 20.0  # s
RACK = {
    # Table 8 cm lower than the other scenes' (model.TABLE_TOP_Z) and the rack closer to the
    # robot: the turned pinch (dex5.PINCH_ROLL) must be held until the tube's bottom is above
    # the other caps, 12 cm up. At 0.92 m that is out of the wrist's yaw range (29 mm and
    # 10 degrees off, the tube tilted with the hand and grazed a neighbour); at 0.84 m, rack at
    # x = 0.40, at most 5 mm and 1.7 degrees, at the top. Lower, the rack's corners go off.
    "table_z": 0.84,
    "position": (0.40, -0.05), "pick": (2, 6), "place": (2, 2), "tube": "sst_13x100",
    # Pinch point from the tube's bottom: the middle of the cap (13x100: 96..111 mm).
    "grasp_offset": (0.0, 0.0, 0.1035), "grasp": "pinch",
    # from above, 5 cm: higher the turned hand is out of the arm's reach and comes down off its path
    "approach": (0.0, 0.0, 0.05),
    "lift": 0.13,  # tube's bottom above the other tubes' caps (114 mm) before it is carried
    "camera": {"lookat": [0.39, -0.06, 0.90], "distance": 0.55, "azimuth": 150.0, "elevation": -30.0, "fovy": 45.0},
}
MAX_TIME_RACK = 40.0  # s


def grasp_offset(kind: str) -> tuple[float, float, float]:
    """Grasp point from the object's origin (the tube's is its bottom, the can's its centre)."""
    if kind == "rack":
        return RACK["grasp_offset"]
    return (0.0, 0.0, OBJECTS["tube"]["height"]) if kind == "tube" else (0.0, 0.0, 0.0)


def rack_layout(pick, hole) -> dict:
    """(row, col) -> tube type of the other tubes: the rack full, but for the fingers' room
    around the tube to take and around the hole."""
    free = {(rc[0] + dr, rc[1] + dc) for rc in (pick, hole) for dc, dr in ((0, 0), *dex5.PINCH_FREE)}
    return {(r, c): ("k2edta_13x75" if c < 5 else "sst_13x100")
            for r in range(L.RACK_D13.rows) for c in range(L.RACK_D13.cols) if (r, c) not in free}


def build_rack(pick=None, hole=None, seed: int = SEED, marker=None, only=None, labels: bool = False,
               round_bottom: bool = False):
    """Model, picked tube's name, placed objects, and the controller's `place` target.
    `pick` / `hole`: (row, col) of the tube to take and of the hole to put it in. `marker`:
    rgba of a square frame drawn on the rack's top around the hole (visual only, no contact).
    `only`: the (row, col) of the other tubes that stay, the rest of the rack empty.
    `labels`: the printed row / column labels around the rack and the camera on it (v9,
    add_rack_labels). `round_bottom`: the tubes end in a half sphere (labware.tube)."""
    import warnings

    pick, hole_rc = pick or RACK["pick"], hole or RACK["place"]
    rack_pos = np.array([*RACK["position"], RACK["table_z"]])
    layout = rack_layout(pick, hole_rc)
    if only is not None:
        layout = {rc: kind for rc, kind in layout.items() if rc in only}
    rack, tubes = L.rack_with_tubes(layout, seed=seed, round_bottom=round_bottom)
    spec = L.TUBES[RACK["tube"]]
    volume = spec.draw_volume * np.random.default_rng(seed + 3).uniform(*L.FILL_RANGE)
    centers = L.RACK_D13.hole_centers()
    pick = centers[pick[0] * L.RACK_D13.cols + pick[1]]
    hole = centers[hole_rc[0] * L.RACK_D13.cols + hole_rc[1]]
    placed = [(rack, rack_pos)] + [(o, rack_pos + rel) for o, rel in tubes]
    placed.append((L.tube(spec, "tube_target", volume, round_bottom), rack_pos + [pick[0], pick[1], L.RACK_D13.plate]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec_m = M.build_spec("tabletop", hands="dex5", table_top_z=RACK["table_z"])
        for obj, pos in placed:
            L.add_mujoco(spec_m, obj, pos)
        if marker is not None:
            add_hole_marker(spec_m, rack_pos + [hole[0], hole[1], L.RACK_D13.size[2]], marker)
        if labels:
            add_rack_labels(spec_m, rack_pos)
        m = spec_m.compile()
    place = {"hole": (rack_pos[:2] + hole).tolist(), "top_z": float(rack_pos[2] + L.RACK_D13.size[2]),
             # held from above the tube swings in the pinch and lets the holes guide it: it is
             # held down through both plates, to 7 mm above the base
             "release_z": float(rack_pos[2] + L.RACK_D13.plate + 0.007), "tube_diameter": spec.outer_diameter,
             "base_z": float(rack_pos[2] + L.RACK_D13.plate)}
    return m, "tube_target", placed, place, [f"tube_{r}_{c}" for r, c in layout]


def add_hole_marker(spec_m, center, rgba, bar: float = 0.002) -> None:
    """Four thin bars on the rack's top, on the bars around a hole: a frame the cameras see,
    with no collision (contype / conaffinity 0)."""
    px, py = (p / 2 for p in L.RACK_D13.pitch)
    for i, (dx, dy, sx, sy) in enumerate(((px, 0, bar, py + bar), (-px, 0, bar, py + bar),
                                          (0, py, px + bar, bar), (0, -py, px + bar, bar))):
        spec_m.worldbody.add_geom(name=f"hole_marker_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.0008],
                                  pos=[center[0] + dx, center[1] + dy, center[2] + 0.0008], rgba=list(rgba),
                                  contype=0, conaffinity=0)


# Printed labels (v9): rows A..E, columns 1..10, as on the tray the rack stands in, so that a
# hole can be named the way a lab names it ("B7") and read from the images. Squares of
# LABEL_SIZE flat on the table, LABEL_GAP off the rack's walls, on all four sides; the text's top
# turned LABEL_HEADING from the world's x axis (toward the robot's side, away from the scene
# camera, which looks at the rack from beyond it: readable in its images). PNGs from
# make_rack_labels.py. Row r is the rack's y index (hole_centers), column c its x index.
LABEL_DIR = Path(__file__).parent / "rack_labels"
LABEL_SIZE = 0.016  # m, under the 18 mm column pitch: about 7 pixels in the rack image
LABEL_GAP = 0.003  # m
LABEL_HEADING = 150.0  # deg, the scene camera's azimuth: the text's top points along its view
ROWS = "ABCDE"


def add_rack_labels(spec_m, rack_pos) -> None:
    """Visual only (contype / conaffinity 0), 0.4 mm thick: nothing touches them. Also the camera
    `rack_cam` (rack_task.Scene aims it)."""
    sx, sy, _ = L.RACK_D13.size
    centers = L.RACK_D13.hole_centers()
    cols = L.RACK_D13.cols
    off = LABEL_GAP + LABEL_SIZE / 2
    items = [(str(c + 1), centers[c][0], side * (sy / 2 + off)) for c in range(cols) for side in (-1, 1)]
    items += [(ROWS[r], side * (sx / 2 + off), centers[r * cols][1]) for r in range(L.RACK_D13.rows) for side in (-1, 1)]
    # the box's top face shows the texture with its top along the geom's +y: turned so that +y lies along LABEL_HEADING
    yaw = np.radians(LABEL_HEADING - 90.0)
    quat = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for text in {t for t, _, _ in items}:
        spec_m.add_texture(name=f"label_{text}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(LABEL_DIR / f"{text}.png"))
        mat = spec_m.add_material(name=f"label_{text}")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"label_{text}"
    for i, (text, x, y) in enumerate(items):
        spec_m.worldbody.add_geom(name=f"rack_label_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                  size=[LABEL_SIZE / 2, LABEL_SIZE / 2, 0.0002], quat=quat,
                                  pos=[rack_pos[0] + x, rack_pos[1] + y, rack_pos[2] + 0.0002],
                                  material=f"label_{text}", contype=0, conaffinity=0)
    spec_m.worldbody.add_camera(name="rack_cam", pos=[0.0, 0.0, 2.0], fovy=30.0)


def run(kind: str = "tube", offset=(0.0, 0.0), render: bool = True, urdf: Path = URDF,
        pick=None, hole=None, seed: int = SEED):
    """Returns the result, the log and the video frames. `offset`: the object is moved by
    this much (m, x y) from the scene's position, without telling the controller. Scene
    `rack`: `pick` / `hole` (row, col), `seed` of the liquid volumes."""
    if kind == "rack":
        cfg_obj = RACK
        m, body, placed, place, others = build_rack(pick, hole, seed)
    else:
        cfg_obj, place, others = OBJECTS[kind], None, []
        m, body, placed = build(kind)
    m.vis.global_.fovy = cfg_obj["camera"]["fovy"]
    d = mujoco.MjData(m)
    obj_q = m.joint(f"{body}_free").qposadr[0]
    can_q = m.joint("can_free").qposadr[0]
    if kind == "can":
        d.qpos[can_q:can_q + 7] = (*cfg_obj["xy"], M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT, 1, 0, 0, 0)
    else:
        d.qpos[can_q:can_q + 3] = (3.0, 3.0, 0.5)
    d.qpos[obj_q:obj_q + 2] += offset
    mujoco.mj_forward(m, d)
    table_z = RACK["table_z"] if kind == "rack" else M.TABLE_TOP_Z
    config = M.lowcmd_config(SIDE, cfg_obj["grasp"])
    robot = MujocoRobot(m, d, config, body, tuple(others))
    extra = {"approach": RACK["approach"], "lift": RACK["lift"], "in_hole": True} if kind == "rack" else {}
    controller = GraspController(str(urdf), config, grasp_offset(kind), place=place, **extra)
    substeps = round(1.0 / (C.FPS * M.TIMESTEP))
    renderer = mujoco.Renderer(m, 480, 640) if render else None
    view = mujoco.MjvCamera()
    view.lookat[:] = cfg_obj["camera"]["lookat"]
    view.distance, view.azimuth, view.elevation = (cfg_obj["camera"][k] for k in ("distance", "azimuth", "elevation"))
    start_z = float(d.qpos[obj_q + 2])
    frames, poses = [], []
    while not controller.finished and d.time < (MAX_TIME_RACK if place else MAX_TIME):
        robot.apply(controller.step(robot.observe()))
        robot.step(substeps)
        poses.append([round(float(v), 5) for v in d.qpos[obj_q:obj_q + 7]])
        if renderer:
            renderer.update_scene(d, camera=view)
            frames.append(renderer.render().copy())
    for entry, pose in zip(controller.log, poses):
        entry["object"] = pose
    last = controller.log[-1]
    result = {"simulator": "mujoco", "object": kind, "phase": controller.phase, "attempts": controller.attempt,
              "time_s": round(d.time, 2), "lift_m": round(float(d.qpos[obj_q + 2] - start_z), 3),
              "upright": round(float(d.xmat[m.body(body).id][8]), 3), "touch_n": last["touch"]}
    if place:
        bottom = d.qpos[obj_q:obj_q + 3]
        result["hole_error_mm"] = round(1000 * float(np.linalg.norm(bottom[:2] - place["hole"])), 2)
        result["bottom_above_base_mm"] = round(1000 * float(bottom[2] - place["base_z"]), 2)
        axis = d.xmat[m.body(body).id].reshape(3, 3)[:, 2]
        result.update(L.seated(bottom, axis, place["hole"], place["base_z"], place["tube_diameter"]))
        result["inserts"] = getattr(controller, "inserts", 0)
        result["touched_others"] = {k: round(v, 2) for k, v in robot.collisions.items()}
        result["first_touch_s"] = min(robot.collision_t.values(), default=None)
    scene = {
        "table": {"center": [*M.TABLE_CENTER_XY, table_z - M.TABLE_HALF[2]], "half_size": list(M.TABLE_HALF)},
        "floor_z": M.FLOOR_Z, "camera": {**cfg_obj["camera"], "position": camera_position(cfg_obj["camera"])},
        "target": body, "pet_ior": L.PET_IOR, "kind": kind, "grasp_offset": list(grasp_offset(kind)),
        "place": place, "base_z": table_z + L.RACK_D13.plate, **extra,
        "others": list(others),  # tubes that must not be touched
        "object_start": [round(float(v), 6) for v in poses[0]] if poses else None,
    }
    if kind == "can":
        scene["can"] = {"radius": M.CAN_RADIUS, "half_height": M.CAN_HALF_HEIGHT, "mass": 0.08, "friction": 1.5}
    else:
        scene["objects"] = L.as_dict(placed)
    return result, controller.log, frames, scene, config


def main(out: Path, kind: str, pick=None, hole=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result, log, frames, scene, config = run(kind, pick=pick, hole=hole)
    (out / "scene.json").write_text(json.dumps({"scene": scene, "config": config}))
    (out / "log.json").write_text(json.dumps({"result": result, "log": log}))
    iio.imwrite(out / "mujoco.mp4", np.stack(frames), fps=C.FPS, codec="libx264")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    cell = [tuple(int(v) for v in a.split(",")) for a in sys.argv[3:5]]  # rack: pick and hole, "row,col"
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "isaac/build/grasp_tube"), sys.argv[2] if len(sys.argv) > 2 else "tube",
         *cell)
