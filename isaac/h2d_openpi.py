"""LoRA fine-tuning of pi0.5-DROID on the rack-task demonstrations, with openpi, on rbsn-ws.

Runs inside the `openpi_server` image (openpi's own environment, its clone mounted at /app,
its cache with the pi05_droid checkpoint at /cache); nothing is installed on the host.
openpi's clone is not modified: the training config is defined here and registered with
openpi's config table at start.

    D="docker run --rm --gpus all --shm-size 16g -v /root/h2d/openpi:/app -v /root/h2d/openpi_cache:/cache \
       -v /root/h2d/isaac_work:/work -e HF_LEROBOT_HOME=/work/lerobot -e OPENPI_DATA_HOME=/cache \
       -e PYTHONPATH=/app/src:/app/packages/openpi-client/src -e XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
       -w /app openpi_server /.venv/bin/python /work/isaac/h2d_openpi.py"
    $D convert /work/demos          # record_pinch_demos.py's episodes -> LeRobot dataset h2d/rack_pinch
    $D norm_stats                   # of our state and actions (the H2-D's joints are not a Franka's)
    $D train --exp-name lora_v1 [--steps 10000]
    $D serve --exp-name lora_v1 --step 9999    # (-p 8000:8000) policy server for pi05_mujoco.py

The model is pi05_droid's (pi0.5, action horizon 15) with LoRA adapters on the PaliGemma
2B backbone and the 300M action expert; the base weights are frozen, no EMA (openpi's LoRA
examples). Data in DROID's format, as the base checkpoint knows it (rack_task.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import runpy
import shutil
import sys

REPO_ID = "h2d/rack_pinch"
CONFIG = "pi05_h2d_rack_lora"
BASE = "/cache/openpi-assets/checkpoints/pi05_droid"
WORK = pathlib.Path("/work")
STILL = 0.02  # rad/s, arm speed below which a demonstration frame is a wait


def moving(actions):
    """Frames of a demonstration that are not waits: the arm moves or the gripper command changes.

    The scripted controller pauses (hand pre-shaped above the rack, fingers settling). A policy
    trained on those frames sees a still scene, learns to stay still there and never leaves it:
    LoRA v1 stopped above the rack in every episode. Replayed without them, the demonstrations
    still succeed (pi05_mujoco.py --replay --drop-still).
    """
    import numpy as np

    gripper_change = np.abs(np.diff(actions[:, 7], prepend=actions[0, 7])) > 1e-3
    return (np.linalg.norm(actions[:, :7], axis=1) >= STILL) | gripper_change


def register(steps: int = 10_000, batch: int = 32) -> None:
    from openpi import transforms as T
    from openpi.models import pi0_config
    from openpi.policies import droid_policy
    from openpi.training import config as C
    from openpi.training import weight_loaders

    @dataclasses.dataclass(frozen=True)
    class H2DRackData(C.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            repack = T.Group(inputs=[T.RepackTransform({
                "observation/exterior_image_1_left": "exterior_image_1_left",
                "observation/wrist_image_left": "wrist_image_left",
                "observation/joint_position": "joint_position",
                "observation/gripper_position": "gripper_position",
                "actions": "actions", "prompt": "prompt"})])
            data = T.Group(inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
                           outputs=[droid_policy.DroidOutputs()])
            return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                       data_transforms=data, model_transforms=C.ModelTransformFactory()(model_config))

    model = pi0_config.Pi0Config(pi05=True, action_horizon=15, paligemma_variant="gemma_2b_lora",
                                 action_expert_variant="gemma_300m_lora")
    cfg = C.TrainConfig(
        name=CONFIG, model=model,
        data=H2DRackData(repo_id=REPO_ID, base_config=C.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{BASE}/params"),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        num_train_steps=steps, batch_size=batch, num_workers=8,
        assets_base_dir=str(WORK / "openpi_assets"), checkpoint_base_dir=str(WORK / "openpi_checkpoints"),
        save_interval=2000, keep_period=2000, log_interval=50, wandb_enabled=False)
    C._CONFIGS_DICT[CONFIG] = cfg  # noqa: SLF001 - openpi has no public registry


def convert(demos: pathlib.Path) -> None:
    import numpy as np
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = HF_LEROBOT_HOME / REPO_ID
    if out.exists():
        shutil.rmtree(out)
    image = {"dtype": "image", "shape": (180, 320, 3), "names": ["height", "width", "channel"]}
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID, robot_type="h2d_dex5", fps=15, image_writer_threads=10, image_writer_processes=5,
        features={"exterior_image_1_left": image, "wrist_image_left": image,
                  "joint_position": {"dtype": "float32", "shape": (7,), "names": ["joint_position"]},
                  "gripper_position": {"dtype": "float32", "shape": (1,), "names": ["gripper_position"]},
                  "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]}})
    kept = [json.loads(line) for line in open(demos / "episodes.jsonl")]
    kept = [r for r in kept if r.get("kept")]
    for r in kept:
        with np.load(demos / f"episode_{r['index']:04d}.npz") as npz:  # read each array once: npz decompresses per access
            task = str(npz["prompt"])
            ep = {k: npz[k] for k in ("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position",
                                      "actions")}
        for i in np.flatnonzero(moving(ep["actions"])):
            dataset.add_frame({k: v[i] for k, v in ep.items()} | {"task": task})
        dataset.save_episode()
    print(f"RESULT {{\"episodes\": {len(kept)}, \"frames\": {dataset.num_frames}}}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["convert", "norm_stats", "train", "serve"])
    parser.add_argument("demos", nargs="?", type=pathlib.Path)
    parser.add_argument("--exp-name", default="lora_v1")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--step", type=int, help="checkpoint to serve")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "convert":
        return convert(args.demos)
    register(args.steps, args.batch)
    sys.path.insert(0, "/app")
    if args.command == "norm_stats":
        from scripts import compute_norm_stats

        return compute_norm_stats.main(CONFIG)
    if args.command == "train":
        from openpi.training import config as C

        from scripts import train

        cfg = dataclasses.replace(C.get_config(CONFIG), exp_name=args.exp_name, resume=args.resume,
                                  overwrite=not args.resume)
        return train.main(cfg)
    ckpt = WORK / "openpi_checkpoints" / CONFIG / args.exp_name / str(args.step)
    sys.argv = ["serve_policy.py", "policy:checkpoint", f"--policy.config={CONFIG}", f"--policy.dir={ckpt}"]
    runpy.run_path("/app/scripts/serve_policy.py", run_name="__main__")


if __name__ == "__main__":
    sys.exit(main())
