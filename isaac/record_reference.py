"""Records a reference grasp in MuJoCo, to replay in Isaac Sim (replay.py) for a sim2sim check.

    uv run python isaac/record_reference.py isaac/build/reference

Scripted pick with the right Dex5: from the zero pose the arm retracts, goes beside the can,
closes the hand, lifts the can by 10 cm and holds it. Writes:
- `trajectory.json`: per control period (30 Hz) the position target of every driven joint,
  the can pose, and the scene (table, can, camera) so that Isaac builds the same one;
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
from h2d_skill.sim import model as M
from h2d_skill.sim.ik import ArmIK

SIDE = "right"
CAN_XY = (0.42, -0.06)  # clear of the hand in the zero pose, reachable from the right
SUBSTEPS = round(1.0 / (C.FPS * M.TIMESTEP))
CAMERA = {"lookat": [0.40, -0.10, 1.00], "distance": 1.1, "azimuth": 215.0, "elevation": -18.0, "fovy": 45.0}


def camera_position(cam: dict) -> list[float]:
    az, el = math.radians(cam["azimuth"]), math.radians(cam["elevation"])
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return (np.array(cam["lookat"]) - cam["distance"] * forward).tolist()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = M.build_model("tabletop", hands="dex5")
    m.vis.global_.fovy = CAMERA["fovy"]
    d = mujoco.MjData(m)
    can_q = m.joint("can_free").qposadr[0]
    d.qpos[can_q:can_q + 7] = (*CAN_XY, M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT, 1, 0, 0, 0)
    mujoco.mj_forward(m, d)

    driven = [m.actuator(a).name for a in range(m.nu)
              if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1]]
    act = {n: m.actuator(n).id for n in driven}
    targets = {n: float(d.qpos[m.joint(n).qposadr[0]]) for n in driven}
    targets.update(C.HELD_JOINTS)
    ik = ArmIK(m, SIDE)
    ik.sync(d.qpos)
    _, quat = ik.pose()
    opened, closed = dex5.open_hand(SIDE), dex5.closed_hand(SIDE)
    renderer = mujoco.Renderer(m, 480, 640)
    view = mujoco.MjvCamera()
    view.lookat[:] = CAMERA["lookat"]
    view.distance, view.azimuth, view.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]
    ticks, frames = [], []

    def tick(closure: float) -> None:
        for n, v in ((n, (1 - closure) * opened[n] + closure * closed[n]) for n in closed):
            targets[n] = float(v)
        for n, a in act.items():
            d.ctrl[a] = targets[n]
        ticks.append({"t": round(d.time, 4), "targets": dict(targets),
                      "can": [round(float(v), 5) for v in d.qpos[can_q:can_q + 7]]})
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

    can = np.array([*CAN_XY, M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT])
    outer = np.array([0.0, -0.12, 0.0])
    move([0.28, -0.20, 1.12], 0, 45)
    move(can + outer + [0, 0, 0.05], 0, 40)
    move(can + outer, 0, 20)
    move(can, 0, 30)
    for k in range(1, 26):
        tick(k / 25)
    move(can + [0, 0, 0.10], 1, 40)
    for _ in range(30):
        tick(1)

    lift = float(d.qpos[can_q + 2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT))
    upright = float(d.xmat[m.body("can").id][8])
    scene = {
        "table": {"center": [*M.TABLE_CENTER_XY, M.TABLE_TOP_Z - M.TABLE_HALF[2]], "half_size": list(M.TABLE_HALF)},
        "can": {"radius": M.CAN_RADIUS, "half_height": M.CAN_HALF_HEIGHT, "mass": 0.08, "friction": 1.5},
        "floor_z": M.FLOOR_Z,
        "camera": {**CAMERA, "position": camera_position(CAMERA)},
    }
    result = {"simulator": "mujoco", "can_lift_m": round(lift, 3), "can_upright": round(upright, 3), "ticks": len(ticks)}
    (out / "trajectory.json").write_text(json.dumps({"dt": 1.0 / C.FPS, "scene": scene, "ticks": ticks, "result": result}))
    iio.imwrite(out / "mujoco.mp4", np.stack(frames), fps=C.FPS, codec="libx264")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "isaac/build/reference"))
