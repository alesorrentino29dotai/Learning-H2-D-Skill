"""Action error of a served checkpoint on demonstrations kept out of its training
(h2d_openpi.py convert --holdout): how far the 16 actions it predicts are from the scripted
controller's, on scenes and states it has never seen.

    ssh -N -L 8000:localhost:8000 rbsn-ws &      # policy server, see isaac/README.md
    uv run --extra pi python isaac/holdout_error.py isaac/build/demos_v6 out.json --indices isaac/build/holdout_tac6.json

As in the training set: only the frames that are not waits (h2d_openpi.moving), the target
of a frame is the joint position actions of the next 16 such frames (the last one repeated
past the end). Every `--every`-th frame is asked. Errors are absolute, over the 7 arm joints
(mrad) and the gripper (0 .. 1), of the first 8 actions (the ones pi05_mujoco.py runs) and of
all 16; by third of the episode too: the last third is the carry and the insertion.
`still_mrad_8`: the same error for a policy that holds the arm where it is, to compare with.
No rollout: one number per checkpoint that does not depend on the luck of 52 episodes, but an
open-loop one, it does not say what the policy does once it is off the demonstrations' path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hole_marker
import mujoco
import numpy as np
import rack_task as T
from h2d_openpi import moving
from pi05_mujoco import OPEN_LOOP, resize_with_pad

HORIZON = 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("demos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--indices", type=Path, required=True, help="json list of the held-out episodes' indices")
    parser.add_argument("--server", default="ws://localhost:8000")
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument("--tactile", choices=["none", "on"], default="on")
    parser.add_argument("--overlay", action="store_true", help="v10 on v9's demonstrations: the ring drawn on their scene and "
                        "rack images and the prompt that goes with it, from their specs (rack_task.overlay_pixels); v13 on "
                        "v12's: on the head's and the wrist's images, at each frame's state (rack_task.robot_marks)")
    args = parser.parse_args()
    from h2d_skill.sim.pi_client import PolicyClient

    policy = PolicyClient(args.server)
    rows = []  # per asked frame: third of the episode, arm error of 8 and of 16 actions (rad), gripper error of 8, arm error of holding still
    indices = json.loads(args.indices.read_text())
    specs = {r["index"]: r["spec"] for r in map(json.loads, (args.demos / "episodes.jsonl").read_text().splitlines())} if args.overlay else {}
    for index in indices:
        with np.load(args.demos / f"episode_{index:04d}.npz") as npz:
            keep = np.flatnonzero(moving(npz["actions"]))
            demo = {k: npz[k][keep] for k in ("exterior_image_1_left", "wrist_image_left", "joint_position",
                                              "gripper_position", "position_actions", "tactile",
                                              *(["exterior_image_2_left"] if "exterior_image_2_left" in npz else []))}
            prompt = str(npz["prompt"])
        n = len(keep)
        robot = None  # v13: the scene of the episode, for the ring in the robot's own cameras' images at each state
        if args.overlay:
            spec = specs[index] | {"overlay": True}
            prompt = T.prompt(spec)
            if "robot" in spec.get("visual", {}):
                robot = T.Scene(spec)
                with np.load(args.demos / f"episode_{index:04d}.npz") as npz:
                    qpos = npz["qpos"][keep]
            else:
                mark = T.overlay_pixels(spec)
        for t in range(0, n, args.every):
            if robot is not None:
                robot.d.qpos[:] = qpos[t]
                mujoco.mj_kinematics(robot.m, robot.d)
                demo["exterior_image_1_left"][t], demo["wrist_image_left"][t] = robot.marked(
                    demo["exterior_image_1_left"][t], demo["wrist_image_left"][t])
            elif args.overlay:
                demo["exterior_image_1_left"][t] = hole_marker.draw(demo["exterior_image_1_left"][t], mark["scene"], "scene")
                demo["exterior_image_2_left"][t] = hole_marker.draw(demo["exterior_image_2_left"][t], mark["rack"], "rack")
            request = {"observation/exterior_image_1_left": resize_with_pad(demo["exterior_image_1_left"][t]),
                       "observation/wrist_image_left": resize_with_pad(demo["wrist_image_left"][t]),
                       "observation/joint_position": demo["joint_position"][t].astype(np.float64),
                       "observation/gripper_position": demo["gripper_position"][t].astype(np.float64), "prompt": prompt}
            if "exterior_image_2_left" in demo:  # v9: the rack close up
                request["observation/exterior_image_2_left"] = demo["exterior_image_2_left"][t]
            if args.tactile == "on":
                request["observation/tactile"] = demo["tactile"][t].astype(np.float64)
            chunk = np.asarray(policy.infer(request)["actions"])[:HORIZON]
            target = demo["position_actions"][np.minimum(np.arange(t, t + HORIZON), n - 1)]
            err = np.abs(chunk - target)
            still = np.abs(demo["joint_position"][t] - target[:OPEN_LOOP, :7]).mean()
            rows.append((min(3 * t // n, 2), err[:OPEN_LOOP, :7].mean(), err[:, :7].mean(), err[:OPEN_LOOP, 7].mean(), still))
        if robot is not None:
            robot.close()
    policy.close()
    rows = np.array(rows)
    result = {"episodes": len(indices), "frames": len(rows),
              "arm_mrad_8": round(1000 * float(rows[:, 1].mean()), 2), "arm_mrad_16": round(1000 * float(rows[:, 2].mean()), 2),
              "gripper_8": round(float(rows[:, 3].mean()), 4), "still_mrad_8": round(1000 * float(rows[:, 4].mean()), 2),
              "arm_mrad_8_thirds": [round(1000 * float(rows[rows[:, 0] == k, 1].mean()), 2) for k in range(3)]}
    args.out.write_text(json.dumps(result))
    print("HOLDOUT " + json.dumps(result))


if __name__ == "__main__":
    main()
