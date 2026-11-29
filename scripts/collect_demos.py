"""Records scripted demonstrations into a LeRobotDataset (v3). All data is synthetic.

    MUJOCO_GL=egl uv run --extra lerobot python scripts/collect_demos.py --episodes 150
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from h2d_skill import constants as C
from h2d_skill.env import H2DPickPlaceEnv
from h2d_skill.expert import ScriptedExpert


def features(image_size: tuple[int, int]) -> dict:
    vector = {"dtype": "float32", "shape": (C.ACTION_DIM,), "names": C.STATE_NAMES}
    image = {"dtype": "video", "shape": (*image_size, 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": vector,
        "action": vector,
        **{f"observation.images.{cam}": image for cam in C.CAMERAS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", default="local/h2d_pick_place")
    parser.add_argument("--root", type=Path, default=Path("data/h2d_pick_place"))
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--jitter", type=float, default=0.01, help="waypoint noise in metres")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.root.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.root} already exists: pass --overwrite to replace it")
        shutil.rmtree(args.root)

    size = (args.height, args.width)
    env = H2DPickPlaceEnv(image_size=size)
    expert = ScriptedExpert(env, np.random.default_rng(args.seed), jitter=args.jitter)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=C.FPS, features=features(size), root=args.root,
        robot_type="unitree_h2d_sim", use_videos=True,
    )

    saved, attempts = 0, 0
    while saved < args.episodes:
        obs, _ = env.reset(seed=args.seed + attempts)
        attempts += 1
        expert.reset()
        success = False
        # Keep recording until the expert is back at the home pose, also after success.
        while not expert.done:
            action = expert.act()
            dataset.add_frame(
                {
                    "observation.state": obs["agent_pos"],
                    "action": action,
                    **{f"observation.images.{cam}": obs["pixels"][cam] for cam in C.CAMERAS},
                    "task": env.task,
                }
            )
            obs, _, terminated, _, _ = env.step(action)
            success = success or terminated
        if success:
            dataset.save_episode()
            saved += 1
            print(f"episode {saved}/{args.episodes} saved ({env.side} arm)", flush=True)
        else:
            dataset.clear_episode_buffer()
            print(f"attempt {attempts} failed: discarded", flush=True)
    dataset.finalize()
    print(f"{saved} episodes ({dataset.num_frames} frames) in {args.root}, {attempts - saved} discarded")


if __name__ == "__main__":
    main()
