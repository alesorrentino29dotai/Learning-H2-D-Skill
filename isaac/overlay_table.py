"""Where v10's ring goes on every episode of a dataset recorded without it (v9's; v13: v12's), and its prompt.

v10 trains on v9's dataset as it is (h2d_openpi.py, tactile_v10): the ring and the prompt are put
on the samples as they are loaded, from the table written here, one entry per episode of the
dataset in its order: {"scene": [u, v], "rack": [u, v], "prompt": ...} (rack_task.overlay_pixels,
rack_task.prompt). Only the recordings' `episodes.jsonl` are read (the specs), not their images.

    python overlay_table.py /work/overlay_h2d_rack_pinch_tac9.json /work/demos_v9_late /work/demos_v9_grasp \
        --holdout /work/holdout_h2d_rack_pinch_tac9.json --speckled /work/speckled_h2d_rack_pinch_tac9.json \
        --tasks /work/lerobot/h2d/rack_pinch_tac9/meta/episodes.jsonl

The episodes are h2d_openpi.py convert's: the kept ones of each directory in turn, but the first
directory's held-out ones (`--holdout`, the indices convert wrote) and the ones it left out as
speckled (`--speckled`, its list). `--tasks`: the dataset's own list of episodes; the table must
have as many, and each episode the prompt the dataset has for it, or nothing is written.

v13, the robot's own cameras (specs with "visual" / "robot": v12's dataset): the wrist camera moves,
so an entry is per frame of the dataset: {"head": [...], "wrist": [...], "prompt": ...}, each
[u, v, radius] or null where the hole is out of the image (rack_task.robot_marks, in the state of
that frame). `--states`: the directories with the episodes' npz (their `qpos` and `actions`: the
recorder's, the rendered ones may be gone), one per directory of demos, in the same order; the
frames are convert's (h2d_openpi.moving) and must be as many as the dataset has for the episode.

    python overlay_table.py /work/overlay_h2d_rack_pinch_tac12.json /work/demos_v12_late_rtx /work/demos_v12_grasp_rtx \
        --states /work/demos_v11_late /work/demos_v11_grasp --holdout /work/holdout_h2d_rack_pinch_tac12.json \
        --tasks /work/lerobot/h2d/rack_pinch_tac12/meta/episodes.jsonl --workers 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import rack_task as T


def robot_entry(job: tuple[dict, str]) -> dict:
    """v13's entry of one episode: the ring in the head's and in the wrist's image at every frame of
    the dataset, from the recorded states."""
    import mujoco
    import numpy as np
    from h2d_openpi import moving

    spec, path = job
    spec = spec | {"overlay": True}
    with np.load(path) as npz:
        qpos, velocity = npz["qpos"], npz["actions"]
    scene = T.Scene(spec)
    marks = []
    for i in np.flatnonzero(moving(velocity)):
        scene.d.qpos[:] = qpos[i]
        mujoco.mj_kinematics(scene.m, scene.d)
        marks.append(T.robot_marks(spec, scene.d, scene.mounts))
    scene.close()
    return {"head": [m["head"] for m in marks], "wrist": [m["wrist"] for m in marks], "prompt": T.prompt(spec)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("demos", nargs="+", type=Path, help="the directories h2d_openpi.py convert was given, in its order")
    parser.add_argument("--holdout", type=Path, help="json list of the first directory's held-out indices")
    parser.add_argument("--speckled", type=Path, help="json list of [directory, index, per mille] left out by convert")
    parser.add_argument("--tasks", type=Path, required=True, help="the dataset's meta/episodes.jsonl")
    parser.add_argument("--states", nargs="+", type=Path, help="v13: the directories with the episodes' npz (qpos, actions), as demos")
    parser.add_argument("--workers", type=int, default=8, help="v13: processes")
    args = parser.parse_args()
    holdout = set(json.loads(args.holdout.read_text())) if args.holdout else set()
    speckled = {(d, i) for d, i, _ in json.loads(args.speckled.read_text())} if args.speckled else set()
    specs, states = [], []
    for n, directory in enumerate(args.demos):
        for r in map(json.loads, (directory / "episodes.jsonl").read_text().splitlines()):
            if r.get("kept") and not (n == 0 and r["index"] in holdout) and (str(directory), r["index"]) not in speckled:
                specs.append(r["spec"])
                states.append(str((args.states[n] if args.states else directory) / f"episode_{r['index']:04d}.npz"))
    episodes = [json.loads(line) for line in args.tasks.read_text().splitlines()]
    tasks = [e["tasks"][0] for e in episodes]
    wrong = [i for i, (spec, task) in enumerate(zip(specs, tasks)) if T.prompt(spec) != task]
    if len(specs) != len(tasks) or wrong:
        sys.exit(f"not the dataset's episodes: {len(specs)} specs, {len(tasks)} episodes, {len(wrong)} with another prompt "
                 f"(first: {wrong[:5]})")
    if any("robot" in spec.get("visual", {}) for spec in specs):  # v13
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers) as pool:
            table = list(pool.map(robot_entry, zip(specs, states), chunksize=4))
        wrong = [i for i, (entry, e) in enumerate(zip(table, episodes)) if len(entry["wrist"]) != e["length"]]
        if wrong:
            sys.exit(f"not the dataset's frames: {len(wrong)} episodes of another length (first: {wrong[:5]})")
        frames = sum(len(t["wrist"]) for t in table)
        seen = {view: sum(m is not None for t in table for m in t[view]) for view in ("head", "wrist")}
        args.out.write_text(json.dumps(table))
        print("RESULT " + json.dumps({"episodes": len(table), "prompts": len({t["prompt"] for t in table}), "frames": frames,
                                      "with_ring": seen}))
        return
    table = [T.overlay_pixels(spec) | {"prompt": T.prompt(spec | {"overlay": True})} for spec in specs]
    args.out.write_text(json.dumps(table))
    print("RESULT " + json.dumps({"episodes": len(table), "prompts": len({t["prompt"] for t in table})}))


if __name__ == "__main__":
    main()
