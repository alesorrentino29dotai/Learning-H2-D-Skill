"""MuJoCo against Isaac Sim on the rack task: what pi05_isaac.py wrote, next to MuJoCo's.

    python isaac/compare_sim2sim.py images <episode_frames.npz> <out.png> [--frames 0,6,12]
    python isaac/compare_sim2sim.py replay <isaac replay dir> <demos dir> [--mujoco <results.json of pi05_mujoco.py --replay>]
    python isaac/compare_sim2sim.py table <mujoco results.json> <isaac results.json> [<isaac results.json> ...]

`images`: the two renderers on the same state (Isaac's physics): for each chosen stored frame
the scene and wrist images of Isaac (RTX) above MuJoCo's, and per image the mean absolute
difference in grey levels (0..255) and the mean colour of each.

`replay`: the recorded demonstrations replayed open loop in Isaac, each next to the same
demonstration as recorded in MuJoCo: where the tube ended, how far the arm's joints were from
the recorded ones at the same frame, and the touch (frames with thumb and index both in
contact, their mean force while so).

`table`: the policy's episodes, scene by scene (same spec seed, same order).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PARTS = ("palm", "thumb", "index", "middle", "ring", "little")  # rack_task.TOUCH_PARTS
SCALE_N = 10.0  # rack_task.TOUCH_SCALE_N


def images(args) -> None:
    f = np.load(args.frames_npz)
    stored = len(f["isaac_scene"])
    chosen = [int(v) for v in args.frames.split(",")] if args.frames else list(np.linspace(0, stored - 1, min(stored, 4)).astype(int))
    every, times = int(f["every"]), f["t"]
    w, h, pad = 320, 180, 16
    sheet = Image.new("RGB", (len(chosen) * 2 * w, 2 * (h + pad)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for c, i in enumerate(chosen):
        for r, renderer in enumerate(("isaac", "mujoco")):
            for k, cam in enumerate(("scene", "wrist")):
                sheet.paste(Image.fromarray(f[f"{renderer}_{cam}"][i]), ((2 * c + k) * w, r * (h + pad) + pad))
            label = "Isaac Sim (RTX)" if renderer == "isaac" else "MuJoCo, the same state"
            draw.text((2 * c * w + 4, r * (h + pad) + 2), f"{label}, t = {times[i * every]:.1f} s", fill=(255, 255, 255))
        for cam in ("scene", "wrist"):
            a, b = f[f"isaac_{cam}"][i].astype(float), f[f"mujoco_{cam}"][i].astype(float)
            print(json.dumps({"frame": int(i), "t": round(float(times[i * every]), 2), "camera": cam,
                              "mean_abs_diff": round(float(np.abs(a - b).mean()), 1),
                              "isaac_mean_rgb": a.mean((0, 1)).round(0).tolist(), "mujoco_mean_rgb": b.mean((0, 1)).round(0).tolist()}))
    sheet.resize((sheet.width * args.zoom, sheet.height * args.zoom), Image.NEAREST).save(args.out)


def pinch(touch: np.ndarray) -> dict:
    """Frames with thumb and index both in contact, and their mean forces (N) over those frames."""
    both = (touch[:, 1] > 0) & (touch[:, 2] > 0)
    force = touch[:, len(PARTS):] * SCALE_N
    return {"frames": int(both.sum()), "first": int(np.argmax(both)) if both.any() else None,
            "thumb_n": round(float(force[both, 1].mean()), 2) if both.any() else None,
            "index_n": round(float(force[both, 2].mean()), 2) if both.any() else None,
            "other_parts_frames": int((touch[:, [0, 3, 4, 5]] > 0).any(axis=1).sum())}


def replay(args) -> None:
    recorded = {r["index"]: r for r in map(json.loads, open(args.demos / "episodes.jsonl"))}
    mujoco = {r["episode"]: r for r in json.load(open(args.mujoco))["results"]} if args.mujoco else {}
    rows = []
    for path in sorted(args.isaac.glob("episode_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        res = json.loads(path.read_text())
        i = res["episode"]
        demo, frames = np.load(args.demos / f"episode_{i:04d}.npz"), np.load(args.isaac / f"episode_{i}_frames.npz")
        n = min(len(demo["joint_position"]), len(frames["arm"]))
        gap = np.abs(frames["arm"][:n] - demo["joint_position"][:n])  # rad, per frame and joint
        tube = frames["tube"]
        row = {"demo": i, "pushes": recorded[i].get("pushes"),
               "mujoco_demo": {k: recorded[i][k] for k in ("in_hole", "max_lift_m", "hole_error_mm")},
               "isaac_replay": {k: res[k] for k in ("in_hole", "max_lift_m", "hole_error_mm", "tilt_deg", "touched_others", "nearest_cap_mm")},
               "arm_gap_mrad": {"median": round(1000 * float(np.median(gap.max(axis=1))), 1), "max": round(1000 * float(gap.max()), 1),
                                "frame_of_max": int(gap.max(axis=1).argmax())},
               "tube_lift_end_of_demo_mm": round(1000 * float(tube[n - 1, 2] - tube[0, 2]), 1),
               "touch_mujoco": pinch(demo["tactile"][:n]), "touch_isaac": pinch(frames["touch"][:n])}
        if i in mujoco:
            row["mujoco_replay"] = {k: mujoco[i][k] for k in ("in_hole", "max_lift_m", "hole_error_mm", "tilt_deg", "touched_others", "nearest_cap_mm")}
        rows.append(row)
        print(json.dumps(row))
    n = max(len(rows), 1)
    print("SUMMARY " + json.dumps({
        "demos": len(rows), "in_hole_mujoco_demo": sum(r["mujoco_demo"]["in_hole"] for r in rows),
        "in_hole_mujoco_replay": sum(r["mujoco_replay"]["in_hole"] for r in rows if "mujoco_replay" in r) if mujoco else None,
        "in_hole_isaac_replay": sum(r["isaac_replay"]["in_hole"] for r in rows),
        "lifted_isaac_replay": sum(r["isaac_replay"]["max_lift_m"] > 0.02 for r in rows),
        "clean_isaac_replay": sum(not r["isaac_replay"]["touched_others"] for r in rows),
        "arm_gap_mrad_median": round(float(np.median([r["arm_gap_mrad"]["median"] for r in rows])), 1) if rows else None,
        "pinch_frames_mujoco_median": float(np.median([r["touch_mujoco"]["frames"] for r in rows])) if rows else None,
        "pinch_frames_isaac_median": float(np.median([r["touch_isaac"]["frames"] for r in rows])) if rows else None}))


def cell(r: dict) -> str:
    where = "in the hole" if r["in_hole"] else f"{r['hole_error_mm']:.0f} mm from it" if r["hole_error_mm"] < 1000 else "off the table"
    return (f"{'lifted' if r['picked'] else 'not lifted'} ({100 * r['max_lift_m']:.0f} cm), cap {r['nearest_cap_mm']:.0f} mm, "
            f"{where}, {len(r['touched_others'])} contacts")


def table(args) -> None:
    runs = [("MuJoCo", json.load(open(args.mujoco))["results"])]
    for path in args.isaac:
        results = json.load(open(path))["results"]
        runs.append((f"Isaac, {results[0].get('images', 'isaac')} images" if results else "Isaac", results))
    by_episode = [{r["episode"]: r for r in results} for _, results in runs]
    shared = sorted(set.intersection(*(set(b) for b in by_episode)))
    print("| scene | " + " | ".join(name for name, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for e in shared:
        spec = by_episode[0][e]["spec"]
        assert all(b[e]["spec"] == spec for b in by_episode), f"episode {e}: not the same spec"
        print(f"| {e}: {spec.get('cap', '')} {tuple(spec['pick'])} to {tuple(spec['hole'])} | " + " | ".join(cell(b[e]) for b in by_episode) + " |")
    for name, key in (("success", "success"), ("in the hole", "in_hole"), ("lifted", "picked")):
        print(f"| {name} | " + " | ".join(f"{sum(b[e][key] for e in shared)} / {len(shared)}" for b in by_episode) + " |")
    print("| no other tube touched | " + " | ".join(f"{sum(not b[e]['touched_others'] for e in shared)} / {len(shared)}" for b in by_episode) + " |")
    print("| nearest cap, median | " + " | ".join(f"{np.median([b[e]['nearest_cap_mm'] for e in shared]):.1f} mm" for b in by_episode) + " |")
    print("| within 10 mm of the cap | " + " | ".join(f"{sum(b[e]['nearest_cap_mm'] <= 10 for e in shared)} / {len(shared)}" for b in by_episode) + " |")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("images")
    p.add_argument("frames_npz", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frames", help="stored frames to show, e.g. 0,6,12 (default: 4 spread over the episode)")
    p.add_argument("--zoom", type=int, default=1)
    p.set_defaults(run=images)
    p = sub.add_parser("replay")
    p.add_argument("isaac", type=Path)
    p.add_argument("demos", type=Path)
    p.add_argument("--mujoco", type=Path)
    p.set_defaults(run=replay)
    p = sub.add_parser("table")
    p.add_argument("mujoco", type=Path)
    p.add_argument("isaac", type=Path, nargs="+")
    p.set_defaults(run=table)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
