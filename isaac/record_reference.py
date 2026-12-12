"""Records a reference grasp in MuJoCo, to replay in Isaac Sim (replay.py) for a sim2sim check.

    uv run python isaac/record_reference.py isaac/build/reference         # the can
    uv run python isaac/record_reference.py isaac/build/reference_tube tube

Scripted pick with the right Dex5: from the zero pose the arm retracts, goes beside the object,
closes the hand, lifts the object by 10 cm and holds it. Objects:
- `can`: the 44 mm can of the tabletop scene, power grasp;
- `tube`: a loose 13x75 K2EDTA tube with a random blood volume, standing on the table next to
  the D13 rack full of tubes (labware.py), tube grasp.
Writes:
- `trajectory.json`: per control period (30 Hz) the position target of every driven joint,
  the object's pose, and the scene (table, objects, camera) so that Isaac builds the same one;
- `mujoco.mp4`: the run seen from the camera that replay.py uses in Isaac.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio
import mujoco
import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.sim import dex5
from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M
from h2d_skill.sim.ik import ArmIK

SIDE = "right"
SUBSTEPS = round(1.0 / (C.FPS * M.TIMESTEP))
SEED = 7
SETTLE = 15  # control periods (0.5 s) of waiting at the grasp before closing the hand
RACK_POS = (0.56, 0.0, M.TABLE_TOP_Z)
OBJECTS = {
    # xy on the table (clear of the hand in the zero pose), grasp height above the table, IK site, grasp
    "can": {"xy": (0.42, -0.06), "height": M.CAN_HALF_HEIGHT, "site": f"{SIDE}_grasp", "grasp": "power",
            "camera": {"lookat": [0.40, -0.10, 1.00], "distance": 1.1, "azimuth": 215.0, "elevation": -18.0, "fovy": 45.0}},
    "tube": {"xy": (0.42, -0.10), "height": 0.045, "site": f"{SIDE}_grasp_tube", "grasp": "tube",
             "camera": {"lookat": [0.46, -0.08, 1.0], "distance": 0.6, "azimuth": 140.0, "elevation": -15.0, "fovy": 45.0}},
}


def camera_position(cam: dict) -> list[float]:
    az, el = math.radians(cam["azimuth"]), math.radians(cam["elevation"])
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return (np.array(cam["lookat"]) - cam["distance"] * forward).tolist()


def build(kind: str):
    """Model, the name of the object to pick, and the lab objects placed in the scene."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spec = M.build_spec("tabletop", hands="dex5")
        placed = []
        if kind == "tube":
            rack, tubes = L.rack_with_tubes(L.demo_layout(), seed=SEED)
            spec_tube = L.TUBES["k2edta_13x75"]
            volume = spec_tube.draw_volume * np.random.default_rng(SEED + 2).uniform(*L.FILL_RANGE)
            target = L.tube(spec_tube, "tube_target", volume)
            placed = [(rack, np.array(RACK_POS))] + [(o, np.array(RACK_POS) + rel) for o, rel in tubes]
            placed.append((target, np.array([*OBJECTS["tube"]["xy"], M.TABLE_TOP_Z])))
            for obj, pos in placed:
                L.add_mujoco(spec, obj, pos)
        m = spec.compile()
    return m, ("can" if kind == "can" else "tube_target"), placed


def main(out: Path, kind: str = "can") -> None:
    cfg = OBJECTS[kind]
    out.mkdir(parents=True, exist_ok=True)
    m, body, placed = build(kind)
    m.vis.global_.fovy = cfg["camera"]["fovy"]
    d = mujoco.MjData(m)
    obj_q = m.joint(f"{body}_free").qposadr[0]
    can_q = m.joint("can_free").qposadr[0]
    if kind == "can":
        d.qpos[can_q:can_q + 7] = (*cfg["xy"], M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT, 1, 0, 0, 0)
    else:
        d.qpos[can_q:can_q + 3] = (3.0, 3.0, 0.5)  # out of the way
    mujoco.mj_forward(m, d)

    driven = [m.actuator(a).name for a in range(m.nu)
              if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1]]
    act = {n: m.actuator(n).id for n in driven}
    targets = {n: float(d.qpos[m.joint(n).qposadr[0]]) for n in driven}
    targets.update(C.HELD_JOINTS)
    ik = ArmIK(m, SIDE, site=cfg["site"])
    ik.sync(d.qpos)
    _, quat = ik.pose()
    opened, closed = dex5.open_hand(SIDE, cfg["grasp"]), dex5.closed_hand(SIDE, cfg["grasp"])
    renderer = mujoco.Renderer(m, 480, 640)
    view = mujoco.MjvCamera()
    view.lookat[:] = cfg["camera"]["lookat"]
    view.distance, view.azimuth, view.elevation = (cfg["camera"][k] for k in ("distance", "azimuth", "elevation"))
    ticks, frames = [], []

    def tick(closure: float) -> None:
        for n in closed:
            targets[n] = float((1 - closure) * opened[n] + closure * closed[n])
        for n, a in act.items():
            d.ctrl[a] = targets[n]
        ticks.append({"t": round(d.time, 4), "targets": dict(targets),
                      "positions": {n: round(float(d.qpos[m.joint(n).qposadr[0]]), 5) for n in targets},
                      "object": [round(float(v), 5) for v in d.qpos[obj_q:obj_q + 7]]})
        mujoco.mj_step(m, d, SUBSTEPS)
        renderer.update_scene(d, camera=view)
        frames.append(renderer.render().copy())

    def move(target, closure: float, steps: int) -> None:
        start = ik.data.site_xpos[ik.site].copy()
        for i in range(1, steps + 1):
            q, _ = ik.solve(start + (np.asarray(target) - start) * i / steps, quat, iters=10)
            for n, v in zip(C.arm_joints(SIDE), q):
                targets[n] = float(v)
            tick(closure)

    start_z = float(d.qpos[obj_q + 2])
    grasp = np.array([*cfg["xy"], M.TABLE_TOP_Z + cfg["height"]])
    outer = np.array([0.0, -0.12, 0.0])
    move([0.28, -0.20, 1.12], 0, 45)
    move(grasp + outer + [0, 0, 0.05], 0, 40)
    move(grasp + outer, 0, 20)
    move(grasp, 0, 30)
    for _ in range(SETTLE):  # let the arm reach the grasp before closing (Isaac's arm lags more)
        tick(0)
    for k in range(1, 26):
        tick(k / 25)
    move(grasp + [0, 0, 0.10], 1, 40)
    for _ in range(30):
        tick(1)

    lift = float(d.qpos[obj_q + 2] - start_z)
    upright = float(d.xmat[m.body(body).id][8])
    camera = {**cfg["camera"], "position": camera_position(cfg["camera"])}
    scene = {
        "table": {"center": [*M.TABLE_CENTER_XY, M.TABLE_TOP_Z - M.TABLE_HALF[2]], "half_size": list(M.TABLE_HALF)},
        "floor_z": M.FLOOR_Z, "camera": camera, "target": body, "pet_ior": L.PET_IOR,
    }
    if kind == "can":
        scene["can"] = {"radius": M.CAN_RADIUS, "half_height": M.CAN_HALF_HEIGHT, "mass": 0.08, "friction": 1.5}
    else:
        scene["objects"] = L.as_dict(placed)
    result = {"simulator": "mujoco", "object": kind, "lift_m": round(lift, 3), "upright": round(upright, 3), "ticks": len(ticks)}
    (out / "trajectory.json").write_text(json.dumps({"dt": 1.0 / C.FPS, "scene": scene, "ticks": ticks, "result": result}))
    iio.imwrite(out / "mujoco.mp4", np.stack(frames), fps=C.FPS, codec="libx264")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "isaac/build/reference"), sys.argv[2] if len(sys.argv) > 2 else "can")
