"""Closed-loop evaluation of a LeRobot policy checkpoint in the H2-D simulation.

    MUJOCO_GL=egl uv run --extra lerobot python scripts/eval_policy.py \
        --policy outputs/pi05_h2d/checkpoints/last/pretrained_model --episodes 50
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from h2d_skill.sim import constants as C
from h2d_skill.training.envs import TASKS, make_env


def to_batch(obs: dict, task: str, device: torch.device) -> dict:
    batch = {"observation.state": torch.from_numpy(obs["agent_pos"]).unsqueeze(0).to(device), "task": [task]}
    for cam in C.CAMERAS:
        image = torch.from_numpy(obs["pixels"][cam]).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{cam}"] = image.unsqueeze(0).to(device)
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help="local checkpoint directory or Hub repo id")
    parser.add_argument("--task", choices=list(TASKS), default="pick_place")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100_000, help="first seed; keep it apart from the training seeds")
    parser.add_argument("--max-steps", type=int, default=None, help="default: the task's episode length")
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--video-dir", type=Path, default=None, help="save the head-camera video of each episode")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = PreTrainedConfig.from_pretrained(args.policy)
    config.device = args.device
    policy = get_policy_class(config.type).from_pretrained(args.policy, config=config).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=args.policy)

    kwargs = {"max_episode_steps": args.max_steps} if args.max_steps else {}
    env = make_env(args.task, image_size=(args.height, args.width), **kwargs)
    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[bool]] = {}
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        policy.reset()
        frames, success, done = [], False, False
        while not done:
            with torch.inference_mode():
                action = postprocessor(policy.select_action(preprocessor(to_batch(obs, env.task, device))))
            obs, _, terminated, truncated, _ = env.step(action.squeeze(0).float().cpu().numpy())
            success, done = terminated, terminated or truncated
            if args.video_dir:
                frames.append(obs["pixels"]["head"])
        group = info.get("side", args.task)
        results.setdefault(group, []).append(success)
        if args.video_dir:
            name = f"episode_{episode:03d}_{'ok' if success else 'fail'}.mp4"
            iio.imwrite(args.video_dir / name, np.stack(frames), fps=C.FPS, codec="libx264")
        print(f"episode {episode + 1}/{args.episodes} ({group}): {'success' if success else 'failure'}", flush=True)

    everything = [s for group in results.values() for s in group]
    print(f"success rate: {np.mean(everything):.1%} ({sum(everything)}/{len(everything)})")
    if len(results) > 1:
        for group, outcomes in results.items():
            print(f"  {group}: {sum(outcomes)}/{len(outcomes)}")


if __name__ == "__main__":
    main()
