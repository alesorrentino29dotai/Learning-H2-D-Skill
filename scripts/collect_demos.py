"""Records scripted demonstrations into a LeRobotDataset (v3). All data is synthetic.

    MUJOCO_GL=egl uv run --extra lerobot python scripts/collect_demos.py --episodes 150
    MUJOCO_GL=egl uv run --extra lerobot python scripts/collect_demos.py --task navigate --episodes 150
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import TASKS, make_env
from h2d_skill.training.experts import make_expert
from h2d_skill.vv.scenarios import VV_SEED_START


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
    parser.add_argument("--task", choices=list(TASKS), default="pick_place")
    parser.add_argument("--repo-id", default=None, help="default: local/h2d_<task>")
    parser.add_argument("--root", type=Path, default=None, help="default: data/h2d_<task>")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--jitter", type=float, default=1.0, help="variation between demonstrations (0 = none)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.repo_id = args.repo_id or f"local/h2d_{args.task}"
    args.root = args.root or Path(f"data/h2d_{args.task}")

    if args.seed + 10 * args.episodes >= VV_SEED_START:
        raise SystemExit(f"seeds from {VV_SEED_START} on are reserved for validation: use a lower --seed")

    if args.root.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.root} already exists: pass --overwrite to replace it")
        shutil.rmtree(args.root)

    size = (args.height, args.width)
    env = make_env(args.task, image_size=size)
    expert = make_expert(env, np.random.default_rng(args.seed), jitter=args.jitter)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=C.FPS, features=features(size), root=args.root,
        robot_type="unitree_h2d_sim", use_videos=True,
    )

    saved, attempts = 0, 0
    while saved < args.episodes:
        obs, _ = env.reset(seed=args.seed + attempts)
        attempts += 1
        expert.reset()
        success, collided, steps = False, False, 0
        # Keep recording until the expert has finished (arm back home, base stopped), also after success.
        while not expert.done and steps < env.max_episode_steps:
            steps += 1
            action = expert.act()
            dataset.add_frame(
                {
                    "observation.state": obs["agent_pos"],
                    "action": action,
                    **{f"observation.images.{cam}": obs["pixels"][cam] for cam in C.CAMERAS},
                    "task": env.task,
                }
            )
            obs, _, terminated, _, info = env.step(action)
            success = success or terminated
            collided = collided or (args.task == "navigate" and info["collisions"] > 0)
        if success and not collided:
            dataset.save_episode()
            saved += 1
            print(f"episode {saved}/{args.episodes} saved", flush=True)
        else:
            dataset.clear_episode_buffer()
            print(f"attempt {attempts} failed: discarded", flush=True)
    dataset.finalize()
    print(f"{saved} episodes ({dataset.num_frames} frames) in {args.root}, {attempts - saved} discarded")


if __name__ == "__main__":
    main()
