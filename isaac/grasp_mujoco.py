"""Closed-loop grasp (grasp_control.py) in MuJoCo; grasp_isaac.py runs the same in Isaac Sim.

    uv run python isaac/grasp_mujoco.py isaac/build/grasp_tube tube
    uv run python isaac/grasp_mujoco.py isaac/build/grasp_can can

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
from record_reference import OBJECTS, SIDE, build, camera_position

from h2d_skill.sim import constants as C
from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M
from h2d_skill.sim.grasp_control import GraspController
from h2d_skill.sim.lowcmd_mujoco import MujocoRobot

URDF = Path(__file__).parent / "build" / "h2d_dex5" / "h2d_dex5.urdf"
MAX_TIME = 20.0  # s


def grasp_offset(kind: str) -> tuple[float, float, float]:
    """Grasp point from the object's origin (the tube's is its bottom, the can's its centre)."""
    return (0.0, 0.0, OBJECTS["tube"]["height"]) if kind == "tube" else (0.0, 0.0, 0.0)


def run(kind: str = "tube", offset=(0.0, 0.0), render: bool = True, urdf: Path = URDF):
    """Returns the result, the log and the video frames. `offset`: the object is moved by
    this much (m, x y) from the scene's position, without telling the controller."""
    cfg_obj = OBJECTS[kind]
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
    config = M.lowcmd_config(SIDE, cfg_obj["grasp"])
    robot = MujocoRobot(m, d, config, body)
    controller = GraspController(str(urdf), config, grasp_offset(kind))
    substeps = round(1.0 / (C.FPS * M.TIMESTEP))
    renderer = mujoco.Renderer(m, 480, 640) if render else None
    view = mujoco.MjvCamera()
    view.lookat[:] = cfg_obj["camera"]["lookat"]
    view.distance, view.azimuth, view.elevation = (cfg_obj["camera"][k] for k in ("distance", "azimuth", "elevation"))
    start_z = float(d.qpos[obj_q + 2])
    frames, poses = [], []
    while not controller.finished and d.time < MAX_TIME:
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
    scene = {
        "table": {"center": [*M.TABLE_CENTER_XY, M.TABLE_TOP_Z - M.TABLE_HALF[2]], "half_size": list(M.TABLE_HALF)},
        "floor_z": M.FLOOR_Z, "camera": {**cfg_obj["camera"], "position": camera_position(cfg_obj["camera"])},
        "target": body, "pet_ior": L.PET_IOR, "kind": kind, "grasp_offset": list(grasp_offset(kind)),
        "object_start": [round(float(v), 6) for v in poses[0]] if poses else None,
    }
    if kind == "can":
        scene["can"] = {"radius": M.CAN_RADIUS, "half_height": M.CAN_HALF_HEIGHT, "mass": 0.08, "friction": 1.5}
    else:
        scene["objects"] = L.as_dict(placed)
    return result, controller.log, frames, scene, config


def main(out: Path, kind: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result, log, frames, scene, config = run(kind)
    (out / "scene.json").write_text(json.dumps({"scene": scene, "config": config}))
    (out / "log.json").write_text(json.dumps({"result": result, "log": log}))
    iio.imwrite(out / "mujoco.mp4", np.stack(frames), fps=C.FPS, codec="libx264")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "isaac/build/grasp_tube"), sys.argv[2] if len(sys.argv) > 2 else "tube")
