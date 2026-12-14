"""Demonstrations of the rack task by the scripted controller (grasp_control.py), recorded as
a policy sees them (rack_task.py: DROID's cameras, state and actions, 15 Hz).

    uv run python isaac/record_pinch_demos.py isaac/build/demos --episodes 300 --workers 12

Every episode draws a scene (rack_task.sample_spec: tube and hole, liquids, rack position,
contact parameters, camera offset). Per policy frame (2 control periods): the two images
and the state before the frame, then the action that reproduces what the controller
commanded over the frame (arm targets as velocity from the previous target, mean closure of
thumb and index as the gripper), and the same as positions (`position_actions`: the arm's
joint targets at the end of the frame, absolute, + the gripper), and the touch before the
frame (`tactile`, rack_task.Scene.touch). Kept as training data only if the tube ends in its hole
and nothing else was touched (`kept`). Writes `episode_<n>.npz` (images uint8, state,
actions, prompt) and `episodes.jsonl` (spec and result of every episode, kept or not).
`--push`: perturbed demonstrations (PUSH_*, below).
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

# Pushes (DART, Laskey et al. 2017): a policy that only saw the expert's own path drifts off
# it in closed loop and meets states it never saw (LoRA v1/v2 stopped above the rack). While
# the hand travels toward the tube, now and then the arm's executed target is pushed off the
# controller's for a few frames; the recorded action is always the controller's, measured from
# the executed target: the way back.
PUSH_PROB = 1 / 8  # per frame, while pushes are allowed
PUSH_FRAMES = (3, 7)
PUSH_SPEED = (0.10, 0.20)  # rad/s, along a random direction of the 7 arm joints
PUSH_DECAY = 0.5  # per frame after a push: the executed target comes back
PUSH_WAYPOINTS = 2  # pushes during the approach, up to its 3rd waypoint (above the tube)
# --push-late (v6): pushes also with the tube in hand, smaller, from the lift until the tube is
# over its hole (not during the insertion): LoRA v5 picks the tube and then lifts it too high,
# lets it tilt, drops it. The pushed demonstrations that lose or tilt the tube are not kept.
PUSH_LATE_PHASES = ("lift", "hold", "carry", "align_hole")
PUSH_LATE_SPEED = (0.05, 0.10)


def record(spec: dict, out: Path | None, index: int, push: bool = False, late: bool = False) -> dict:
    scene = T.Scene(spec)
    cfg = scene.config
    controller = GraspController(str(G.URDF), cfg, G.grasp_offset("rack"), place=scene.place,
                                 approach=G.RACK["approach"], lift=G.RACK["lift"], in_hole=True)
    rng = np.random.default_rng(spec["seed"] + 101)
    q = scene.robot.observe().q
    target = np.array([q[n] for n in cfg["arm"]])  # executed arm target at the end of the last frame
    offset, velocity, left = np.zeros(len(cfg["arm"])), np.zeros(len(cfg["arm"])), 0
    closure, pushed = 0.0, 0
    frames = {"exterior_image_1_left": [], "wrist_image_left": [], "joint_position": [], "gripper_position": [], "actions": [],
              "position_actions": [], "tactile": []}
    tick = 0
    while not controller.finished and scene.d.time < T.MAX_TIME:
        obs = scene.robot.observe()
        if tick % T.TICKS == 0:
            ext, wrist = scene.views(obs.q)
            joints, grip = scene.state(obs.q, closure)
            for k, v in zip(("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position", "tactile"),
                            (ext, wrist, joints, grip, scene.touch())):
                frames[k].append(v)
            if left > 0:
                offset += velocity / T.POLICY_HZ
                left -= 1
            else:
                offset *= PUSH_DECAY
                early = controller.phase == "approach" and getattr(controller, "waypoint", 99) <= PUSH_WAYPOINTS
                held = late and controller.phase in PUSH_LATE_PHASES
                if push and (early or held) and rng.random() < PUSH_PROB:
                    direction = rng.normal(size=len(offset))
                    velocity = direction / np.linalg.norm(direction) * rng.uniform(*(PUSH_SPEED if early else PUSH_LATE_SPEED))
                    left, pushed = int(rng.integers(PUSH_FRAMES[0], PUSH_FRAMES[1] + 1)), pushed + 1
        cmd = controller.step(obs)
        for n, o in zip(cfg["arm"], offset):
            cmd[n].q += float(o)
        scene.step(cmd)
        tick += 1
        if tick % T.TICKS == 0:  # end of the frame: the controller's command, as one DROID action
            q_cmd = np.array([cmd[n].q for n in cfg["arm"]]) - offset
            closure = float(np.mean([controller.closure[f] for f in cfg["grip"]]))
            frames["actions"].append(np.concatenate([(q_cmd - target) * T.POLICY_HZ, [closure]]).astype(np.float32))
            frames["position_actions"].append(np.concatenate([q_cmd, [closure]]).astype(np.float32))
            target = q_cmd + offset
    n = len(frames["actions"])
    result = {"index": index, "spec": spec, "prompt": T.prompt(spec), "phase": controller.phase, "frames": n,
              "pushes": pushed, **scene.result()}
    result["kept"] = bool(controller.phase == "done" and result["in_hole"] and not result["touched_others"])
    if out is not None and result["kept"]:
        np.savez_compressed(out / f"episode_{index:04d}.npz", prompt=T.prompt(spec),
                            **{k: np.stack(v[:n]) for k, v in frames.items()})
    scene.close()
    return result


def _job(args):
    spec, out, index, push, late = args
    try:
        return record(spec, out, index, push, late)
    except Exception as e:  # noqa: BLE001 - one bad episode must not stop the others
        return {"index": index, "spec": spec, "kept": False, "error": repr(e)[:300]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="of the episode specs (evaluation uses others)")
    parser.add_argument("--push", action="store_true", help="push the arm off the controller's path (DART)")
    parser.add_argument("--push-late", action="store_true", help="with --push: also with the tube in hand (v6)")
    parser.add_argument("--colors", action="store_true", help="coloured target and marked hole (rack_task)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    jobs = [(T.sample_spec(rng, args.colors), args.out, i, args.push, args.push_late) for i in range(args.episodes)]
    log_path = args.out / "episodes.jsonl"  # an interrupted run goes on: the logged episodes are not redone
    done = {json.loads(line)["index"] for line in log_path.open()} if log_path.exists() else set()
    jobs = [j for j in jobs if j[2] not in done]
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
