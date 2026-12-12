"""pi0.5 on the rack task in MuJoCo, zero-shot: the policy drives the H2-D's right arm and hand.

    ssh -N -L 8000:localhost:8000 rbsn-ws &      # policy server, see isaac/README.md
    uv run --extra pi python isaac/pi05_mujoco.py isaac/build/pi05_zero_shot --episodes 5

The policy is openpi's `pi05_droid` checkpoint: pi0.5 fine-tuned on DROID (a Franka Panda
with a parallel gripper, two cameras). Nothing here is trained for the H2-D, the Dex5 or this
task: this is the "before" measure of the fine-tuning. What the policy gets and gives, in
DROID's terms:
- images: the scene camera (as the exterior camera) and a camera that follows the right hand
  (as the wrist camera), 224 x 224;
- state: the 7 joint positions of the H2-D's right arm (rad, in its own order and zeros: not
  a Franka's) and the hand's closure (0 open .. 1 closed) as the gripper position;
- actions: chunks of 15 joint velocities (rad/s) + gripper position at 15 Hz; the first 8 of
  each are run, then the policy is asked again. Velocities are integrated into position
  targets for the arm's motors, the gripper position becomes the closure of the thumb-index
  pinch (dex5.pinch_hand). Motors as grasp_control: position targets with the same gains,
  gravity compensated with tau, the left arm held.

Scene and metrics are those of grasp_mujoco.py's `rack` (pick (2, 6), place (2, 2), the
other tubes around): tube in the hole, error to the hole's centre, highest lift, contacts of
the hand or the tube with any other tube. Writes per episode `episode_<n>.mp4` (scene camera
| wrist camera, as the policy sees them) and `results.json`. Prints one RESULT line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio
import mujoco
import numpy as np
from grasp_mujoco import RACK, URDF, build_rack
from PIL import Image, ImageDraw, ImageFont

from h2d_skill.sim import constants as C
from h2d_skill.sim import labware as L
from h2d_skill.sim import model as M
from h2d_skill.sim.grasp_control import MotorCmd
from h2d_skill.sim.kinematics import UrdfModel
from h2d_skill.sim.lowcmd_mujoco import MujocoRobot
from h2d_skill.sim.pi_client import PolicyClient

PROMPT = "pick up the tube with the yellow cap and put it in the empty hole on the left"
POLICY_HZ = 15  # DROID's control rate
OPEN_LOOP = 8  # actions run from each chunk before asking again (openpi's DROID example)
MAX_TIME = 40.0  # s
SIZE = 224


def resize_with_pad(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """As openpi_client.image_tools: keep the aspect ratio, pad with black."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    small = Image.fromarray(image).resize((round(w * scale), round(h * scale)), Image.BILINEAR)
    out = Image.new("RGB", (size, size))
    out.paste(small, ((size - small.width) // 2, (size - small.height) // 2))
    return np.asarray(out)


def wrist_camera(view: mujoco.MjvCamera, pose: np.ndarray, point: np.ndarray) -> None:
    """Free camera on the palm's side of the hand, toward the wrist, looking at the pinch point
    between the fingertips (a camera on the wrist, as DROID's)."""
    rot = pose[:3, :3]
    target = rot @ point + pose[:3, 3]
    eye = target + rot @ np.array([0.0, -0.07, 0.07])  # out of the palm (+z) and back toward the wrist (-y)
    forward = (target - eye) / np.linalg.norm(target - eye)
    view.lookat[:] = target
    view.distance = float(np.linalg.norm(target - eye))
    view.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    view.elevation = float(np.degrees(np.arcsin(forward[2])))


def episode(policy: PolicyClient, seed: int, prompt: str, out: Path, index: int) -> dict:
    m, body, placed, place, others = build_rack(seed=seed)
    d = mujoco.MjData(m)
    can = m.joint("can_free").qposadr[0]
    d.qpos[can:can + 3] = (3.0, 3.0, 0.5)  # the tabletop scene's can: out of the way, as in grasp_mujoco.py
    mujoco.mj_forward(m, d)
    config = M.lowcmd_config("right", "pinch")
    robot = MujocoRobot(m, d, config, body, tuple(others))
    kin = UrdfModel(str(URDF))
    arm, other, hand = config["arm"], config["other_arm"], config["hand_driven"]
    lo = np.array([kin.joints[n].limit[0] for n in arm])
    hi = np.array([kin.joints[n].limit[1] for n in arm])
    substeps = round(1.0 / (C.FPS * M.TIMESTEP))
    ticks_per_action = round(C.FPS / POLICY_HZ)

    renderer = mujoco.Renderer(m, 480, 640)
    scene_cam, hand_cam = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam = RACK["camera"]
    scene_cam.lookat[:] = cam["lookat"]
    scene_cam.distance, scene_cam.azimuth, scene_cam.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
    m.vis.global_.fovy = cam["fovy"]
    font = ImageFont.load_default(size=16)

    obs = robot.observe()
    q_hold = {n: obs.q[n] for n in other}
    target = np.array([obs.q[n] for n in arm])
    closure, chunk, used = 0.0, None, OPEN_LOOP
    start_z, top_z = float(obs.object_pose[2]), float(obs.object_pose[2])
    frames, latencies, actions = [], [], []
    tick = 0
    while d.time < MAX_TIME:
        obs = robot.observe()
        top_z = max(top_z, float(obs.object_pose[2]))
        renderer.update_scene(d, camera=scene_cam)
        scene_img = renderer.render().copy()
        wrist_camera(hand_cam, kin.fk(obs.q)[config["site_link"]], np.array(config["site_point"]))
        renderer.update_scene(d, camera=hand_cam)
        hand_img = renderer.render().copy()
        if tick % ticks_per_action == 0:
            if used >= OPEN_LOOP:
                request = {
                    "observation/exterior_image_1_left": resize_with_pad(scene_img),
                    "observation/wrist_image_left": resize_with_pad(hand_img),
                    "observation/joint_position": np.array([obs.q[n] for n in arm]),
                    "observation/gripper_position": np.array([closure]),
                    "prompt": prompt,
                }
                t0 = time.perf_counter()
                chunk = np.asarray(policy.infer(request)["actions"])
                latencies.append(time.perf_counter() - t0)
                used = 0
            action = chunk[used]
            used += 1
            actions.append([round(float(v), 4) for v in action])
            target = np.clip(target + action[:7] / POLICY_HZ, lo, hi)
            closure = float(np.clip(action[7], 0.0, 1.0))
        gravity = kin.gravity(obs.q, arm + other + hand)
        cmd = {}
        for n, v in zip(arm, target):
            kp, kd = config["arm_gains"][n]
            cmd[n] = MotorCmd(float(v), kp=kp, kd=kd, tau=gravity[n])
        for n in other:
            kp, kd = config["arm_gains"][n]
            cmd[n] = MotorCmd(q_hold[n], kp=kp, kd=kd, tau=gravity[n])
        kp, kd = config["hand_gains"]
        for n in hand:
            q = config["open"][n] + closure * (config["closed"][n] - config["open"][n])
            cmd[n] = MotorCmd(q, kp=kp, kd=kd, tau=gravity[n])
        robot.apply(cmd)
        robot.step(substeps)
        tick += 1

        frame = Image.fromarray(np.concatenate([scene_img, hand_img], axis=1))
        draw = ImageDraw.Draw(frame)
        draw.rectangle([0, 0, 1280, 24], fill=(0, 0, 0))
        draw.text((6, 3), f"pi0.5-DROID zero-shot | episode {index} | t {d.time:5.1f} s | \"{prompt}\"",
                  fill=(255, 255, 255), font=font)
        draw.text((646, 450), "wrist camera (policy input)", fill=(255, 255, 255), font=font)
        frames.append(np.asarray(frame))

    bottom = d.qpos[m.joint(f"{body}_free").qposadr[0]:][:3]
    hole_error = float(np.linalg.norm(bottom[:2] - place["hole"]))
    above_base = float(bottom[2] - M.TABLE_TOP_Z - L.RACK_D13.plate)
    result = {
        "episode": index, "seed": seed, "prompt": prompt, "time_s": round(d.time, 2),
        "max_lift_m": round(top_z - start_z, 3), "picked": top_z - start_z > 0.02,
        "hole_error_mm": round(1000 * hole_error, 2), "bottom_above_base_mm": round(1000 * above_base, 2),
        "in_hole": hole_error < 0.001 and above_base < 0.005,
        "touched_others": len(robot.collisions), "queries": len(latencies),
        "latency_ms": round(1000 * float(np.median(latencies)), 1) if latencies else None,
    }
    iio.imwrite(out / f"episode_{index}.mp4", np.stack(frames), fps=C.FPS, codec="libx264")
    (out / f"episode_{index}_actions.json").write_text(json.dumps(actions))
    renderer.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--server", default="ws://localhost:8000")
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    policy = PolicyClient(args.server)
    results = []
    for i in range(args.episodes):
        r = episode(policy, seed=7 + i, prompt=args.prompt, out=args.out, index=i)
        print(json.dumps(r), flush=True)
        results.append(r)
    policy.close()
    summary = {
        "policy": "pi05_droid (zero-shot)", "episodes": len(results),
        "success_rate": sum(r["in_hole"] and r["touched_others"] == 0 for r in results) / len(results),
        "pick_rate": sum(r["picked"] for r in results) / len(results),
        "clean_rate": sum(r["touched_others"] == 0 for r in results) / len(results),
        "results": results,
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "results"}))


if __name__ == "__main__":
    sys.exit(main())
