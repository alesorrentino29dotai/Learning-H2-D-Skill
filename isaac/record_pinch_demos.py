"""Demonstrations of the rack task by the scripted controller (grasp_control.py), recorded as
a policy sees them (rack_task.py: DROID's cameras, state and actions, 15 Hz).

    uv run python isaac/record_pinch_demos.py isaac/build/demos --episodes 300 --workers 12

Every episode draws a scene (rack_task.sample_spec: tube and hole, liquids, rack position,
contact parameters, camera offset). Per policy frame (2 control periods): the two images
and the state before the frame, then the action that reproduces what the controller
commanded over the frame (arm targets as velocity from the previous target, mean closure of
thumb and index as the gripper). Kept as training data only if the tube ends in its hole
and nothing else was touched (`kept`). Writes `episode_<n>.npz` (images uint8, state,
actions, prompt) and `episodes.jsonl` (spec and result of every episode, kept or not).
Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import grasp_mujoco as G
import numpy as np
import rack_task as T

from h2d_skill.sim.grasp_control import GraspController


def record(spec: dict, out: Path | None, index: int) -> dict:
    scene = T.Scene(spec)
    cfg = scene.config
    controller = GraspController(str(G.URDF), cfg, G.grasp_offset("rack"), place=scene.place,
                                 approach=G.RACK["approach"], lift=G.RACK["lift"], in_hole=True)
    q = scene.robot.observe().q
    target = np.array([q[n] for n in cfg["arm"]])
    closure = 0.0
    frames = {"exterior_image_1_left": [], "wrist_image_left": [], "joint_position": [], "gripper_position": [], "actions": []}
    tick = 0
    while not controller.finished and scene.d.time < T.MAX_TIME:
        obs = scene.robot.observe()
        if tick % T.TICKS == 0:
            ext, wrist = scene.views(obs.q)
            joints, grip = scene.state(obs.q, closure)
            for k, v in zip(("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position"),
                            (ext, wrist, joints, grip)):
                frames[k].append(v)
        cmd = controller.step(obs)
        scene.step(cmd)
        tick += 1
        if tick % T.TICKS == 0:  # end of the frame: what the controller commanded, as one DROID action
            q_cmd = np.array([cmd[n].q for n in cfg["arm"]])
            closure = float(np.mean([controller.closure[f] for f in cfg["grip"]]))
            frames["actions"].append(np.concatenate([(q_cmd - target) * T.POLICY_HZ, [closure]]).astype(np.float32))
            target = q_cmd
    n = len(frames["actions"])
    result = {"index": index, "spec": spec, "prompt": T.prompt(spec), "phase": controller.phase, "frames": n,
              **scene.result()}
    result["kept"] = bool(controller.phase == "done" and result["in_hole"] and not result["touched_others"])
    if out is not None and result["kept"]:
        np.savez_compressed(out / f"episode_{index:04d}.npz", prompt=T.prompt(spec),
                            **{k: np.stack(v[:n]) for k, v in frames.items()})
    scene.close()
    return result


def _job(args):
    spec, out, index = args
    try:
        return record(spec, out, index)
    except Exception as e:  # noqa: BLE001 - one bad episode must not stop the others
        return {"index": index, "spec": spec, "kept": False, "error": repr(e)[:300]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="of the episode specs (evaluation uses others)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    jobs = [(T.sample_spec(rng), args.out, i) for i in range(args.episodes)]
    kept = 0
    with ProcessPoolExecutor(args.workers) as pool, open(args.out / "episodes.jsonl", "a") as log:
        for r in pool.map(_job, jobs):
            kept += r["kept"]
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"{r['index']:4d} kept {kept} {r.get('phase', r.get('error'))} {r.get('in_hole')} "
                  f"{len(r.get('touched_others', {}))} {r.get('time_s')}", flush=True)
    print("RESULT " + json.dumps({"episodes": args.episodes, "kept": kept}))


if __name__ == "__main__":
    sys.exit(main())
