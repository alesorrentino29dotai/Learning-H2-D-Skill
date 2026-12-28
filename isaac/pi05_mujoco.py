"""A pi0.5 policy (openpi, DROID format) on the rack task in MuJoCo: the policy drives the
H2-D's right arm and the Dex5's thumb-index pinch.

    ssh -N -L 8000:localhost:8000 rbsn-ws &      # policy server, see isaac/README.md
    uv run --extra pi python isaac/pi05_mujoco.py isaac/build/pi05_eval --episodes 50 --label zero-shot
    uv run python isaac/pi05_mujoco.py isaac/build/replay --replay isaac/build/demos   # no server

Scene, cameras, state and actions: rack_task.py (DROID's: two 320 x 180 images, 7 arm joints
+ gripper, joint velocities + gripper position at 15 Hz). Chunks of actions are asked of the
server and the first 8 of each are run (openpi's DROID example). Episodes are drawn by
rack_task.sample_spec from `--seed` (1000: not the demonstrations' 0).

`--replay <demos dir>`: instead of the server, each recorded demonstration's own actions,
in the same chunks, on its own scene: a test that the recorded actions mean, run by this
client, what the controller did (it should succeed as the controller did).

Metrics per episode: tube in the hole (rack_task / labware.seated), tube lifted more than
2 cm, contacts of the hand or the tube with any other tube, time. Success: in the hole and
nothing else touched. Writes `episode_<n>.mp4` (scene | wrist camera, as the policy sees
them) for the first `--videos`, and `results.json`; prints one RESULT line. `--overview`:
also `episode_<n>_overview.mp4`, the robot's whole upper body at the rack (rack_task.OVERVIEW).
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
import numpy as np
import rack_task as T
from h2d_openpi import moving
from PIL import Image, ImageDraw, ImageFont

OPEN_LOOP = 8  # actions run from each chunk before asking again (openpi's DROID example)
SIZE = 224


def resize_with_pad(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """As openpi_client.image_tools: keep the aspect ratio, pad with black."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    small = Image.fromarray(image).resize((round(w * scale), round(h * scale)), Image.BILINEAR)
    out = Image.new("RGB", (size, size))
    out.paste(small, ((size - small.width) // 2, (size - small.height) // 2))
    return np.asarray(out)


def side_by_side(*images: np.ndarray) -> np.ndarray:
    """The images in a row, the shorter ones on black down to the tallest (v12's two differ in height)."""
    height = max(image.shape[0] for image in images)
    return np.concatenate([np.pad(image, ((0, height - image.shape[0]), (0, 0), (0, 0))) for image in images], axis=1)


class ReplayPolicy:
    """A recorded demonstration's actions, served in chunks as a policy server would."""

    def __init__(self, actions: np.ndarray, positions: bool, open_loop: int, horizon: int = 16):
        self.actions, self.positions, self.open_loop, self.horizon, self.frame = actions, positions, open_loop, horizon, 0

    def infer(self, request: dict) -> dict:
        chunk = self.actions[self.frame:self.frame + self.horizon]
        if len(chunk) < self.horizon:  # past the end: hold still (last target / zero velocity), gripper as last
            rest = np.repeat(self.actions[-1:], self.horizon - len(chunk), axis=0)
            if not self.positions:
                rest[:, :7] = 0.0
            chunk = np.concatenate([chunk, rest]) if len(chunk) else rest
        self.frame += self.open_loop
        return {"actions": chunk}


def episode(policy, spec: dict, index: int, out: Path, video: bool, label: str, max_time: float = T.MAX_TIME,
            positions: bool = False, open_loop: int = OPEN_LOOP, tactile: str = "none", overview: bool = False,
            every_frame: bool = True) -> dict:
    """`every_frame` False: the images are made only for the frames that need them, those the policy
    is asked at and, with `video`, all (a renderer that takes long: rack_isaac.RenderedScene)."""
    scene = T.Scene(spec)
    prompt = T.prompt(spec)
    q = scene.robot.observe().q
    motors = T.DroidMotors(scene, q, positions)
    font = ImageFont.load_default(size=14)
    chunk, used, latencies, frames, wide, tick = None, open_loop, [], [], [], 0
    cap = scene.m.geom("tube_target_cap").id
    point = np.array(scene.config["site_point"])
    nearest = (np.inf, np.inf)  # closest the pinch point came to the target tube's cap: 3D, horizontal (m)
    while scene.d.time < max_time:
        obs = scene.robot.observe()
        if tick % T.TICKS == 0:
            pose = scene.kin.fk(obs.q)[scene.config["site_link"]]
            gap = pose[:3, :3] @ point + pose[:3, 3] - scene.d.geom_xpos[cap]
            if np.linalg.norm(gap) < nearest[0]:
                nearest = (float(np.linalg.norm(gap)), float(np.linalg.norm(gap[:2])))
            if every_frame or video or used >= open_loop:
                ext, wrist = scene.views(obs.q)
            if used >= open_loop:
                joints, grip = scene.state(obs.q, motors.closure)
                request = {"observation/exterior_image_1_left": resize_with_pad(ext),
                           "observation/wrist_image_left": resize_with_pad(wrist),
                           "observation/joint_position": joints.astype(np.float64),
                           "observation/gripper_position": grip.astype(np.float64), "prompt": prompt,
                           **scene.rack_request()}
                if tactile != "none":  # "off": the policy is told nothing touches (does it use touch?)
                    touch = scene.touch() if tactile == "on" else np.zeros(2 * len(T.TOUCH_PARTS), np.float32)
                    request["observation/tactile"] = touch.astype(np.float64)
                t0 = time.perf_counter()
                chunk = np.asarray(policy.infer(request)["actions"])
                latencies.append(time.perf_counter() - t0)
                used = 0
            motors.act(chunk[used])
            used += 1
            if video:
                frame = Image.fromarray(side_by_side(ext, wrist))
                frame = frame.resize((2 * frame.width, 2 * frame.height))  # 1280 x 360 of the two 320 x 180
                draw = ImageDraw.Draw(frame)
                draw.rectangle([0, 0, frame.width, 20], fill=(0, 0, 0))
                draw.text((6, 2), f"{label} | t {scene.d.time:4.1f} s | \"{prompt}\"", fill=(255, 255, 255), font=font)
                frames.append(np.asarray(frame))
                if overview:
                    frame = Image.fromarray(scene.overview())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle([0, 0, frame.width, 20], fill=(0, 0, 0))
                    draw.text((6, 2), f"{label} | t {scene.d.time:4.1f} s", fill=(255, 255, 255), font=font)
                    wide.append(np.asarray(frame))
        scene.step(motors.commands(obs.q))
        tick += 1
    result = {"episode": index, "spec": spec, "prompt": prompt, **scene.result(), "queries": len(latencies),
              "nearest_cap_mm": round(1000 * nearest[0], 1), "nearest_cap_xy_mm": round(1000 * nearest[1], 1),
              "latency_ms": round(1000 * float(np.median(latencies)), 1) if latencies else None}
    result["success"] = bool(result["in_hole"] and not result["touched_others"])
    if video and frames:
        iio.imwrite(out / f"episode_{index}.mp4", np.stack(frames), fps=T.POLICY_HZ, codec="libx264")
    if wide:
        iio.imwrite(out / f"episode_{index}_overview.mp4", np.stack(wide), fps=T.POLICY_HZ, codec="libx264")
    scene.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--server", default="ws://localhost:8000")
    parser.add_argument("--label", default="pi0.5-DROID")
    parser.add_argument("--videos", type=int, default=3)
    parser.add_argument("--replay", type=Path, help="directory of recorded demonstrations")
    parser.add_argument("--drop-still", action="store_true", help="replay without the waits (h2d_openpi.moving)")
    parser.add_argument("--actions", choices=["velocity", "position"], default="velocity",
                        help="what the policy (or the replayed demo) outputs: joint velocities or joint positions")
    parser.add_argument("--open-loop", type=int, default=OPEN_LOOP, help="actions run from each chunk before asking again")
    parser.add_argument("--colors", action="store_true", help="coloured target and marked hole (rack_task)")
    parser.add_argument("--sparse", action="store_true", help="rack empty but for the target and the distractors")
    parser.add_argument("--labels", action="store_true", help="with --colors: the hole named by the rack's labels (v9)")
    parser.add_argument("--overlay", action="store_true", help="with --labels: the hole marked by the software's ring, not named (v10)")
    parser.add_argument("--round", action="store_true", help="the tubes end in a half sphere, as a Vacutainer does, not flat (labware.tube)")
    parser.add_argument("--overview", action="store_true", help="also film the robot's whole upper body (episode_<n>_overview.mp4)")
    parser.add_argument("--tactile", choices=["none", "on", "off"], default="none",
                        help="send the touch (v5 policies); off: send zeros, an ablation")
    args = parser.parse_args()
    positions = args.actions == "position"
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    if args.replay:
        recorded = [json.loads(line) for line in open(args.replay / "episodes.jsonl")]
        recorded = [r for r in recorded if r.get("kept")][:args.episodes]
        for r in recorded:
            demo = np.load(args.replay / f"episode_{r['index']:04d}.npz")
            actions = demo["position_actions" if positions else "actions"]
            if args.drop_still:
                actions = actions[moving(demo["actions"])]
            res = episode(ReplayPolicy(actions, positions, args.open_loop), r["spec"], r["index"], args.out,
                          len(results) < args.videos, "replay of the scripted demo",
                          max_time=len(actions) / T.POLICY_HZ + 1.0, positions=positions, open_loop=args.open_loop,
                          overview=args.overview)
            print(json.dumps({k: res[k] for k in ("episode", "success", "in_hole", "picked", "nearest_cap_mm", "touched_others", "time_s")}), flush=True)
            results.append(res)
    else:
        from h2d_skill.sim.pi_client import PolicyClient

        policy = PolicyClient(args.server)
        rng = np.random.default_rng(args.seed)
        for i in range(args.episodes):
            res = episode(policy, T.sample_spec(rng, args.colors, labels=args.labels, overlay=args.overlay) | ({"sparse": True} if args.sparse else {})
                          | ({"round": True} if args.round else {}), i, args.out, i < args.videos, args.label,
                          positions=positions, open_loop=args.open_loop, tactile=args.tactile, overview=args.overview)
            print(json.dumps({k: res[k] for k in ("episode", "success", "in_hole", "picked", "nearest_cap_mm", "touched_others", "time_s")}), flush=True)
            results.append(res)
        policy.close()
    n = max(len(results), 1)
    summary = {"policy": "replay" if args.replay else args.label, "episodes": n,
               "success_rate": sum(r["success"] for r in results) / n,
               "in_hole_rate": sum(r["in_hole"] for r in results) / n,
               "pick_rate": sum(r["picked"] for r in results) / n,
               "clean_rate": sum(not r["touched_others"] for r in results) / n, "results": results}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "results"}))


if __name__ == "__main__":
    sys.exit(main())
