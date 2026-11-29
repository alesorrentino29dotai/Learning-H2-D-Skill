"""Runs one scripted episode and saves a video of the three cameras side by side.

    MUJOCO_GL=egl uv run python scripts/render_preview.py --out preview.mp4
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v3 as iio
import numpy as np

from h2d_skill import constants as C
from h2d_skill.env import H2DPickPlaceEnv
from h2d_skill.expert import ScriptedExpert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="preview.mp4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--side", choices=C.SIDES, default=None)
    args = parser.parse_args()

    env = H2DPickPlaceEnv()
    obs, _ = env.reset(seed=args.seed, options={"side": args.side})
    expert = ScriptedExpert(env)
    expert.reset()
    frames, success = [], False
    while not expert.done:
        obs, _, terminated, _, _ = env.step(expert.act())
        success = success or terminated
        frames.append(np.concatenate([obs["pixels"][cam] for cam in C.CAMERAS], axis=1))
    iio.imwrite(args.out, np.stack(frames), fps=C.FPS, codec="libx264")
    print(f"{len(frames)} frames, success={success}, saved to {args.out}")


if __name__ == "__main__":
    main()
