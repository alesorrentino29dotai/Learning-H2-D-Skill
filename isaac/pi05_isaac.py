"""A pi0.5 policy (openpi, DROID format) on the rack task in Isaac Sim: pi05_mujoco.py's
episode loop (request to the policy server, chunks, metrics, videos) on rack_isaac.IsaacScene
in place of the MuJoCo scene. Same episodes for the same `--seed`.

    R="docker run --rm --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network host \
       -v ~/h2d/isaac_work:/work -e H2D_PYDEPS=/work/sim2sim/pydeps \
       --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1"
    $R /work/sim2sim/repo/isaac/pi05_isaac.py /work/sim2sim/out/eval --episodes 13 --seed 1000 \
       --server ws://localhost:8001 --actions position --tactile on --colors --jobs 4
    $R /work/sim2sim/repo/isaac/pi05_isaac.py /work/sim2sim/out/replay --replay /work/demos_v6 \
       --actions position --episodes 6 --jobs 3                                  # no server

H2D_PYDEPS: a directory with mujoco, msgpack, gymnasium and av for Isaac's Python 3.12
(pip install --target, nothing in the image is touched): the MuJoCo scene of each episode is
built next to Isaac's (rack_isaac.py).

One Isaac Sim process per episode (`--only <n>`, started by this script, `--jobs` at a time);
about 0.1 x real time on the CPU physics pipeline.

`--images mujoco`: the policy is sent MuJoCo's render of Isaac's state instead of Isaac's own
(RTX) images: Isaac's physics with the images the policy was trained on.

`--physics mujoco`: the episode runs in MuJoCo and Isaac only renders its states
(rack_isaac.RenderedScene): the closed loop of a policy trained on rendered demonstrations (v11,
v12), in the physics they were recorded in and on the images it was trained on. The images are
made only at the frames the policy is asked at (and at all of a filmed episode). The scenes
are drawn as the demonstrations' with the recorder's flags (--rand --round --rigid --visual) and
--robot-cameras (v12: the head's and the right wrist's images, rack_task.with_robot_cameras;
v13, with --overlay: the software's ring on both, rack_task.robot_marks);
H2D_LOOK=rtx shows a spec's "visual" look. An interrupted run goes on (--resume). Scored by phase
with phases.py, as every evaluation.

    H2D_LOOK=rtx $R /work/sim2sim/repo_v12/isaac/pi05_isaac.py /work/sim2sim/out/v12 --physics mujoco \
       --episodes 38 --seed 2000 --server ws://localhost:8001 --actions position --tactile on \
       --colors --labels --round --rigid --visual --robot-cameras --jobs 4

Besides pi05_mujoco.py's outputs, per episode: `episode_<n>_frames.npz` (both renderers'
images of the same state, touch, arm joints, tube pose) and, with `--videos`,
`episode_<n>_renderers.mp4` (top: what Isaac renders, bottom: what MuJoCo renders of it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for extra in (os.environ.get("H2D_PYDEPS"), str(HERE), str(HERE.parent / "src")):
    if extra and extra not in sys.path:
        sys.path.append(extra)
os.environ.setdefault("MUJOCO_GL", "egl")

import isaac_child
import numpy as np  # noqa: E402

KEYS = ("episode", "success", "in_hole", "picked", "nearest_cap_mm", "touched_others", "time_s")


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=13)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--server", default="ws://localhost:8001")
    parser.add_argument("--label", default="pi0.5 in Isaac Sim")
    parser.add_argument("--videos", type=int, default=3)
    parser.add_argument("--replay", type=Path, help="directory of recorded demonstrations")
    parser.add_argument("--actions", choices=["velocity", "position"], default="position")
    parser.add_argument("--open-loop", type=int, default=8)
    parser.add_argument("--colors", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--labels", action="store_true", help="with --colors: the hole named by the rack's labels (v9)")
    parser.add_argument("--overlay", action="store_true", help="with --labels: the hole marked by the software's ring, not named (v10)")
    parser.add_argument("--rand", action="store_true", help="domain randomization (domain_rand.py, v7r)")
    parser.add_argument("--round", action="store_true", help="the tubes end in a half sphere, as a Vacutainer does")
    parser.add_argument("--rigid", action="store_true", help="stiff tube / rack contacts (v11)")
    parser.add_argument("--visual", action="store_true", help="the cameras' poses, the table's height and the scene's look "
                        "drawn per episode (v11, visual_rand.py)")
    parser.add_argument("--robot-cameras", action="store_true",
                        help="v12: the policy's images are the robot's own cameras' (the head's crop, the right wrist's)")
    parser.add_argument("--physics", choices=["isaac", "mujoco"], default="isaac",
                        help="mujoco: the episode runs in MuJoCo, Isaac renders its states (rack_isaac.RenderedScene)")
    parser.add_argument("--resume", action="store_true", help="do not run again the episodes whose result is in the directory")
    parser.add_argument("--overview", action="store_true")
    parser.add_argument("--tactile", choices=["none", "on", "off"], default="none")
    parser.add_argument("--images", choices=["isaac", "mujoco"], default="isaac", help="the renderer whose images the policy gets")
    parser.add_argument("--max-time", type=float, help="seconds per episode (default: rack_task.MAX_TIME, or the demonstration's length)")
    parser.add_argument("--jobs", type=int, default=1, help="Isaac Sim processes at a time")
    parser.add_argument("--only", type=int, help="run this one episode (position in the list) in this process")
    return parser.parse_args()


def episodes(args) -> list[dict]:
    """What to run: {"index", "spec"} and, for a replay, the demonstration's file."""
    import rack_task as T

    def robot(spec: dict) -> dict:  # v12: the robot's own cameras; v13: and the software's ring on their images
        return (T.with_robot_cameras(spec) if args.robot_cameras else spec) | ({"overlay": True} if args.overlay else {})

    if args.replay:
        recorded = [json.loads(line) for line in open(args.replay / "episodes.jsonl")]
        return [{"index": r["index"], "spec": robot(r["spec"]), "demo": str(args.replay / f"episode_{r['index']:04d}.npz")}
                for r in recorded if r.get("kept")][:args.episodes]
    rng = np.random.default_rng(args.seed)
    extra = ({"sparse": True} if args.sparse else {}) | ({"round": True} if args.round else {})
    return [{"index": i, "spec": robot(T.sample_spec(rng, args.colors, rand=args.rand, labels=args.labels, overlay=args.overlay,
                                                     visual=args.visual, rigid=args.rigid) | extra)}
            for i in range(args.episodes)]


def run_one(args, todo: dict, position: int) -> None:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    import imageio.v3 as iio
    import pi05_mujoco as P
    import rack_isaac as R
    import rack_task as T

    R.IsaacScene.IMAGES, R.IsaacScene.WIDE = args.images, args.overview
    rendered = args.physics == "mujoco"  # MuJoCo's physics, Isaac's images
    T.Scene = R.RenderedScene if rendered else R.IsaacScene  # pi05_mujoco.episode builds its scene as T.Scene(spec)
    positions, video, index = args.actions == "position", position < args.videos, todo["index"]
    if args.replay:
        demo = np.load(todo["demo"])
        actions = demo["position_actions" if positions else "actions"]
        policy = P.ReplayPolicy(actions, positions, args.open_loop)
        label = "replay of the scripted demo, " + ("MuJoCo, Isaac's images" if rendered else "Isaac Sim")
        max_time, tactile = args.max_time or len(actions) / T.POLICY_HZ + 1.0, "none"
    else:
        from h2d_skill.sim.pi_client import PolicyClient

        policy, label = PolicyClient(args.server), f"{args.label} | {args.physics} physics, {args.images} images"
        max_time, tactile = args.max_time or T.MAX_TIME, args.tactile
    result = P.episode(policy, todo["spec"], index, args.out, video, label, max_time=max_time, positions=positions,
                       open_loop=args.open_loop, tactile=tactile, overview=args.overview, every_frame=not rendered)
    scene = R.IsaacScene.last
    scene.save_frames(args.out / f"episode_{index}_frames.npz")
    if video:
        rows = [np.concatenate([P.side_by_side(f[f"{r}_scene"], f[f"{r}_wrist"]) for r in ("isaac", "mujoco")], axis=0)
                for f in scene.frames]
        iio.imwrite(args.out / f"episode_{index}_renderers.mp4", np.stack(rows).repeat(2, axis=1).repeat(2, axis=2),
                    fps=T.POLICY_HZ, codec="libx264")
    (args.out / f"episode_{index}.json").write_text(json.dumps(result))
    print("EPISODE " + json.dumps({k: result[k] for k in KEYS}), flush=True)
    if not args.replay:
        policy.close()
    app.close()


def main() -> None:
    args = parse()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = episodes(args)
    if args.only is not None:
        return run_one(args, todo[args.only], args.only)

    def child(position: int) -> None:
        done = args.out / f"episode_{todo[position]['index']}.json"
        if args.resume and done.exists():  # run by an earlier, interrupted run
            return
        with open(args.out / f"episode_{todo[position]['index']}.log", "w") as log:
            isaac_child.run([sys.executable, *sys.argv, "--only", str(position)], log, done)
        print(json.dumps({k: json.loads(done.read_text())[k] for k in KEYS}) if done.exists()
              else f"episode {todo[position]['index']}: failed, see {log.name}", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(child, range(len(todo))))
    results = [json.loads(f.read_text()) for f in (args.out / f"episode_{t['index']}.json" for t in todo) if f.exists()]
    n = max(len(results), 1)
    summary = {"policy": "replay" if args.replay else args.label, "simulator": args.physics, "images": args.images,
               "episodes": len(results), "failed_to_run": len(todo) - len(results),
               "success_rate": sum(r["success"] for r in results) / n, "in_hole_rate": sum(r["in_hole"] for r in results) / n,
               "pick_rate": sum(r["picked"] for r in results) / n,
               "clean_rate": sum(not r["touched_others"] for r in results) / n, "results": results}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "results"}))


if __name__ == "__main__":
    sys.exit(main())
