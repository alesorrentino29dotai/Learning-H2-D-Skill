"""Recorded MuJoCo demonstrations rendered again by Isaac Sim's RTX: MuJoCo's physics, Isaac's images.

    R="docker run --rm --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network host \
       -v ~/h2d/isaac_work:/work -e H2D_PYDEPS=/work/sim2sim/pydeps \
       --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1"
    $R /work/sim2sim/repo/isaac/render_isaac.py /work/demos_probe /work/sim2sim/out/render_probe --episodes 20 --jobs 3

For every kept episode of the demonstrations (record_pinch_demos.py, with `qpos`: MuJoCo's whole
state at each policy frame) the scene of its spec is built in Isaac Sim (rack_isaac.IsaacScene) and
every frame's state shown and rendered (IsaacScene.show): no physics of Isaac's own. Writes
`episode_<n>.npz`, the demonstration with the two or three camera images replaced by Isaac's (or
added, if it was recorded with --no-images), and `episodes.jsonl` with the rendered episodes'
lines: a demonstrations directory as the recorder's, for h2d_openpi.py convert. The look is
rack_isaac's (H2D_LOOK, H2D_SUBFRAMES); with H2D_LOOK=rtx a spec's "visual" look is shown
(visual_rand.py: table, floor, room, lamp, exposure). An interrupted run goes on: the episodes
already rendered are not redone. With --robot-cameras (v12) the two images are those of the robot's
own cameras, the head's crop and the right wrist's (rack_task.with_robot_cameras), whatever
cameras the demonstrations were recorded for: the states are the same.

Per episode, `episode_<n>.json`:
- `start_s`: from the process's start to the first frame (Isaac Sim, the stage, the materials);
- `s_per_frame`: per policy frame, the three images; `images_per_s`; `rss_gb`: the process's peak memory;
and, if the demonstration has MuJoCo's images:
- `diff`: mean absolute difference from MuJoCo's recorded image, grey levels of 255, per camera;
- `lag`: the same on the frames where the arm moves, against MuJoCo's image one frame earlier, of
  the same frame and one later: the smallest must be the middle one, or Isaac shows another state
  (20 of 20 episodes of the pilot, both looks).
One Isaac Sim process per episode (`--only <n>`, `--jobs` at a time), as pi05_isaac.py. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = time.time()
HERE = Path(__file__).resolve().parent
for extra in (os.environ.get("H2D_PYDEPS"), str(HERE), str(HERE.parent / "src")):
    if extra and extra not in sys.path:
        sys.path.append(extra)

import isaac_child
import numpy as np

IMAGES = ("exterior_image_1_left", "wrist_image_left", "exterior_image_2_left")
MOVING = 0.02  # rad/s, of the fastest arm joint: frames where the hand moves in the images


def kept(demos: Path, episodes: int) -> list[dict]:
    with open(demos / "episodes.jsonl") as log:
        return [r for r in map(json.loads, log) if r.get("kept")][:episodes]


def run_one(demos: Path, out: Path, record: dict, robot_cameras: bool = False) -> None:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    import rack_isaac as R

    if robot_cameras:  # v12: its seed's, kept in the rendered episode's line
        record = record | {"spec": R.T.with_robot_cameras(record["spec"])}

    index = record["index"]
    with np.load(demos / f"episode_{index:04d}.npz") as npz:
        demo = {k: npz[k] for k in npz.files}
    scene = R.IsaacScene(record["spec"])
    start = time.time() - START
    names = IMAGES if scene.cam_rack is not None else IMAGES[:2]
    recorded = [k for k in names if k in demo]  # MuJoCo's images of the same frames, if the recorder kept them
    rendered = {k: [] for k in names}
    t0 = time.time()
    for qpos in demo["qpos"]:
        for k, image in zip(IMAGES, scene.show(qpos)):
            if image is not None:
                rendered[k].append(image)
    seconds = time.time() - t0
    rendered = {k: np.stack(v) for k, v in rendered.items()}
    frames = len(demo["qpos"])

    def difference(a, b) -> float:
        return round(float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()), 2)

    moving = np.flatnonzero(np.abs(demo["actions"][:, :7]).max(axis=1) > MOVING)
    moving = moving[(moving > 0) & (moving < frames - 1)]
    stats = {"index": index, "frames": frames, "start_s": round(start, 1), "render_s": round(seconds, 1),
             "s_per_frame": round(seconds / frames, 3), "images_per_s": round(frames * len(names) / seconds, 1),
             "rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
             "look": R.LOOK, "subframes": R.SUBFRAMES,
             "cameras": len(names),
             "diff": {k: difference(rendered[k], demo[k][:frames]) for k in recorded},
             "lag": {k: [difference(rendered[k][moving], demo[k][moving + o]) for o in (-1, 0, 1)] for k in recorded},
             "moving_frames": len(moving)}
    np.savez_compressed(out / f"episode_{index:04d}.npz", **(demo | rendered))
    (out / f"episode_{index:04d}.json").write_text(json.dumps(stats | {"record": record}))
    print("EPISODE " + json.dumps(stats), flush=True)
    scene.close()
    app.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("demos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1, help="Isaac Sim processes at a time")
    parser.add_argument("--only", type=int, help="render this one episode (position in the list) in this process")
    parser.add_argument("--robot-cameras", action="store_true",
                        help="v12: the images of the robot's own cameras (the head's crop, the right wrist's), no rack close-up")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = kept(args.demos, args.episodes)
    if args.only is not None:
        return run_one(args.demos, args.out, todo[args.only], args.robot_cameras)
    t0 = time.time()

    def child(position: int) -> None:
        index = todo[position]["index"]
        done = args.out / f"episode_{index:04d}.json"
        if done.exists():  # rendered by an earlier, interrupted run
            return
        with open(args.out / f"episode_{index:04d}.log", "w") as log:
            isaac_child.run([sys.executable, *sys.argv, "--only", str(position)], log, done)
        print(json.dumps({k: v for k, v in json.loads(done.read_text()).items() if k != "record"}) if done.exists()
              else f"episode {index}: failed, see {args.out / f'episode_{index:04d}.log'}", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(child, range(len(todo))))
    done = [json.loads(f.read_text()) for f in (args.out / f"episode_{t['index']:04d}.json" for t in todo) if f.exists()]
    with open(args.out / "episodes.jsonl", "w") as log:
        log.writelines(json.dumps(d["record"]) + "\n" for d in done)
    frames = sum(d["frames"] for d in done)
    wall = time.time() - t0
    print("RESULT " + json.dumps({
        "episodes": len(done), "failed": len(todo) - len(done), "jobs": args.jobs, "frames": frames, "wall_s": round(wall),
        "wall_s_per_episode": round(wall / max(len(done), 1), 1),
        "images_per_s_wall": round(sum(d["frames"] * d["cameras"] for d in done) / wall, 1),
        "start_s_median": float(np.median([d["start_s"] for d in done])) if done else None,
        "s_per_frame_median": float(np.median([d["s_per_frame"] for d in done])) if done else None,
        "rss_gb_max": max((d["rss_gb"] for d in done), default=None),
        "diff_median": {k: float(np.median([d["diff"][k] for d in done])) for k in (done[0]["diff"] if done else {})},
        "lag_ok": sum(all(v[1] <= min(v[0], v[2]) for v in d["lag"].values()) for d in done if d["lag"])}))


if __name__ == "__main__":
    sys.exit(main())
