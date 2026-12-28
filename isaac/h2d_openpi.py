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
    # joint position actions (v4): --actions position on every command, demos recorded with
    # record_pinch_demos.py (position_actions), the client run with --actions position
    $D train --actions position --exp-name lora_v4 --steps 20000 --keep 4000
    # v10 (--actions tactile_v10): no convert, it trains on v9's dataset with the ring drawn on the
    # samples as they are loaded (hole_marker.py next to this file, overlay_table.py's table in
    # /work), and no norm_stats, v9's are its own (same states and actions): copy
    # openpi_assets/pi05_h2d_rack_tac9_lora/h2d to openpi_assets/pi05_h2d_rack_tac10_lora/h2d
    # v13 (--actions tactile_v13): the same on v12's dataset (the ring on the robot's own cameras' images)

The model is pi0.5 with LoRA adapters on the PaliGemma 2B backbone and the 300M action expert;
the base weights are frozen, no EMA (openpi's LoRA examples). Weights: pi05_droid for the velocity
variant (v1-v3, horizon 15), pi05_base for every position variant (v4 on, horizon 16). DROID is
only the data format (camera names, 7 joints and a gripper, openpi's DroidInputs / DroidOutputs),
the one openpi's own DROID fine-tune from pi05_base uses (rack_task.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import pathlib
import runpy
import shutil
import sys

# Two action spaces, one LoRA config each:
# - velocity (v1-v3): DROID's joint velocities, from pi05_droid, as that checkpoint was trained;
# - position (v4): joint position targets, delta to the state for the arm, absolute gripper,
#   from pi05_base. openpi's DROID recipe: "we do not recommend training with joint velocity
#   actions and instead use joint position actions" (examples/droid/README_train.md), and its
#   position fine-tune (pi05_full_droid_finetune) starts from pi05_base, horizon 16.
VARIANTS = {
    "velocity": {"config": "pi05_h2d_rack_lora", "repo_id": "h2d/rack_pinch", "horizon": 15, "delta": False,
                 "weights": "/cache/openpi-assets/checkpoints/pi05_droid/params", "key": "actions"},
    "position": {"config": "pi05_h2d_rack_pos_lora", "repo_id": "h2d/rack_pinch_pos", "horizon": 16, "delta": True,
                 "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions"},
    # v5: as position, and the hand's touch appended to the state (rack_task.Scene.touch: 12
    # values already in 0 .. 1, normalized by a fixed identity range, not by quantiles)
    "tactile": {"config": "pi05_h2d_rack_tac_lora", "repo_id": "h2d/rack_pinch_tac", "horizon": 16, "delta": True,
                "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12},
    # v6: as tactile, on demonstrations that are also pushed with the tube in hand
    # (record_pinch_demos.py --push --push-late --colors); its own dataset, norm stats and checkpoints
    "tactile_v6": {"config": "pi05_h2d_rack_tac6_lora", "repo_id": "h2d/rack_pinch_tac6", "horizon": 16, "delta": True,
                   "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12},
    # v7: v6's demonstrations, + pushed on the way down to the cap (record_pinch_demos.py --push-grasp),
    # + started where the v6 policy left the scene (dagger_demos.py): convert takes all the directories
    "tactile_v7": {"config": "pi05_h2d_rack_tac7_lora", "repo_id": "h2d/rack_pinch_tac7", "horizon": 16, "delta": True,
                   "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12},
    # v7r: as v7, on demonstrations recorded with domain randomization (record_pinch_demos.py and
    # dagger_demos.py --rand: contacts, masses, damping, latency, lights; domain_rand.py), and noise on
    # the state and the touch of the training samples (TouchInputs.noise)
    "tactile_v7r": {"config": "pi05_h2d_rack_tac7r_lora", "repo_id": "h2d/rack_pinch_tac7r", "horizon": 16, "delta": True,
                    "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                    "noise": True, "max_speckle": 5.0},
    # v8: v7r's data + takeovers while the v7r policy carries the tube (dagger_demos.py --when carry)
    "tactile_v8": {"config": "pi05_h2d_rack_tac8_lora", "repo_id": "h2d/rack_pinch_tac8", "horizon": 16, "delta": True,
                   "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                   "noise": True, "max_speckle": 5.0},
    # v9: the hole named by the rack's printed labels ("hole B7"), no frame on it, and a third image,
    # the rack close up (rack_task.RACK_VIEW), in pi0.5's third camera slot; v7r's recipe, recorded anew
    # (record_pinch_demos.py --labels)
    "tactile_v9": {"config": "pi05_h2d_rack_tac9_lora", "repo_id": "h2d/rack_pinch_tac9", "horizon": 16, "delta": True,
                   "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                   "noise": True, "max_speckle": 5.0, "rack": 224},
    # v10: v9's dataset as it is, the hole marked by a ring that software draws on the scene and rack
    # images and not named in the prompt (hole_marker.py). No dataset of its own: the ring and the
    # prompt are put on v9's samples as they are loaded (TouchInputs.overlay), from `overlay`, the
    # table overlay_table.py writes (per episode of the dataset: the ring's pixels, the prompt)
    "tactile_v10": {"config": "pi05_h2d_rack_tac10_lora", "repo_id": "h2d/rack_pinch_tac9", "horizon": 16, "delta": True,
                    "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                    "noise": True, "max_speckle": 5.0, "rack": 224, "overlay": "overlay_h2d_rack_pinch_tac9.json"},
    # v11: for the real robot, with no real images. v9's task and recipe with round-bottomed tubes and
    # stiff tube / rack contacts, the cameras' poses, the table's height and the scene's look drawn per
    # episode (visual_rand.py); the physics recorded in MuJoCo, every image rendered by Isaac Sim's RTX
    # (render_isaac.py, collect_v11.sh). No max_speckle: it measures MuJoCo's shadow acne, and RTX's
    # images are grainy all over
    "tactile_v11": {"config": "pi05_h2d_rack_tac11_lora", "repo_id": "h2d/rack_pinch_tac11", "horizon": 16, "delta": True,
                    "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                    "noise": True, "rack": 224},
    # v12: v11's demonstrations seen by the robot's own cameras (rack_task.HEAD_CAMERA, WRIST_CAMERA:
    # the H2-D has no camera on the bench): the head's crop and the right wrist's image, of their own
    # sizes ("images"), and no rack close-up (pi0.5's third image slot stays masked, as until v8)
    "tactile_v12": {"config": "pi05_h2d_rack_tac12_lora", "repo_id": "h2d/rack_pinch_tac12", "horizon": 16, "delta": True,
                    "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                    "noise": True, "images": {"exterior_image_1_left": (224, 272), "wrist_image_left": (240, 320)}},
    # v13: v12's dataset as it is, the hole marked by the software's ring on the head's and on the
    # wrist's image and not named in the prompt, as v10 on v9's: no camera of the robot reads the rack's
    # labels (4 pixels a hole in the head's image). The wrist's ring moves with the hand: the table
    # has it per frame (overlay_table.py --states). No convert; norm stats: v12's, copied
    "tactile_v13": {"config": "pi05_h2d_rack_tac13_lora", "repo_id": "h2d/rack_pinch_tac12", "horizon": 16, "delta": True,
                    "weights": "gs://openpi-assets/checkpoints/pi05_base/params", "key": "position_actions", "tactile": 12,
                    "noise": True, "images": {"exterior_image_1_left": (224, 272), "wrist_image_left": (240, 320)},
                    "overlay": "overlay_h2d_rack_pinch_tac12.json"},
}
WORK = pathlib.Path("/work")
STILL = 0.02  # rad/s, arm speed below which a demonstration frame is a wait
# v7r's noise on the training samples (estimates, not measured on the H2-D): joint and gripper
# state, the touch forces (of the 0 .. 1 scale) and the chance that a contact flag reads wrong
STATE_NOISE = 0.01  # rad, standard deviation
TOUCH_NOISE = 0.02
FLAG_FLIP = 0.02


def speckle(image) -> float:
    """Per mille of an image's pixels that are isolated dark dots: darker by over 25 grey levels than
    every pixel 2 away around them. MuJoCo's shadow acne under some of domain_rand's light
    directions covers floor and wall with such dots (about 1 v7r episode in 5, 16 Dec 2026), which no
    camera and no other simulator shows; a variant's `max_speckle` leaves those episodes out of its
    dataset. The rack's edges and the checker floor give 2 .. 3.6 per mille (v6's 521 kept episodes,
    fixed lights): the threshold is 5."""
    import numpy as np

    grey = image.astype(np.float32).mean(axis=2)
    pad = np.pad(grey, 2, mode="edge")
    ring = np.stack([pad[2 + dy:2 + dy + grey.shape[0], 2 + dx:2 + dx + grey.shape[1]]
                     for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx])
    return float(((ring.min(axis=0) - grey) > 25).mean()) * 1000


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


@functools.cache
def overlay_table(path: str) -> list[dict]:
    """overlay_table.py's table, read once per process (the data loader's workers each read theirs)."""
    return json.loads(pathlib.Path(path).read_text())


@dataclasses.dataclass(frozen=True)
class TouchInputs:
    """DROID's inputs, then the touch appended to the state. At module level: the data loader's
    worker processes receive the transforms pickled."""

    model_type: object = None
    noise: bool = False
    rack: bool = False  # v9: the rack's close-up image in pi0.5's third camera slot (DroidInputs leaves it empty, masked)
    overlay: str | None = None  # v10: the table of the ring and the prompt to put on the training samples

    def __call__(self, data: dict) -> dict:
        import numpy as np
        from openpi.policies import droid_policy

        out = droid_policy.DroidInputs(model_type=self.model_type)(data)
        touch = np.asarray(data["observation/tactile"], np.float32)
        # `noise`: training samples only, which carry actions (a served observation does not). Before
        # DeltaActions, so that the delta is taken to the noisy state, as a robot applies it.
        if self.noise and "actions" in data:
            rng = np.random.default_rng()
            out["state"] = out["state"] + rng.normal(0.0, STATE_NOISE, out["state"].shape).astype(np.float32)
            half = len(touch) // 2  # flags, then forces
            flags = np.where(rng.random(half) < FLAG_FLIP, 1.0 - touch[:half], touch[:half])
            forces = np.clip(touch[half:] + rng.normal(0.0, TOUCH_NOISE, half), 0.0, 1.0)
            touch = np.concatenate([flags, forces]).astype(np.float32)
        out["state"] = np.concatenate([out["state"], touch])
        if self.rack:
            out["image"]["right_wrist_0_rgb"] = droid_policy._parse_image(data["observation/exterior_image_2_left"])  # noqa: SLF001
            out["image_mask"]["right_wrist_0_rgb"] = np.True_
        # v10, training samples only: a served observation comes with the ring and its prompt from the
        # client (rack_task.Scene). Before openpi resizes the images, as the client draws it.
        if self.overlay and "actions" in data:
            import hole_marker

            mark = overlay_table(self.overlay)[int(data["episode_index"])]
            if "head" in mark:  # v13, the robot's own cameras: per frame, [u, v, radius] or None (out of the image)
                frame = int(data["frame_index"])
                for slot, view in (("base_0_rgb", "head"), ("left_wrist_0_rgb", "wrist")):
                    if (ring := mark[view][frame]) is not None:
                        out["image"][slot] = hole_marker.draw(out["image"][slot], ring[:2], view, ring[2])
            else:
                out["image"]["base_0_rgb"] = hole_marker.draw(out["image"]["base_0_rgb"], mark["scene"], "scene")
                out["image"]["right_wrist_0_rgb"] = hole_marker.draw(out["image"]["right_wrist_0_rgb"], mark["rack"], "rack")
            out["prompt"] = mark["prompt"]
        return out


def register(steps: int = 10_000, batch: int = 32, keep: int = 2000, lr: float | None = None,
             decay: int | None = None) -> None:
    from openpi import transforms as T
    from openpi.models import pi0_config
    from openpi.policies import droid_policy
    from openpi.training import config as C
    from openpi.training import optimizer, weight_loaders

    # --lr: openpi's cosine schedule (warmup 1000, decay over 30 000 steps to a tenth) at another peak;
    # its default peak is 2.5e-5, and the LoRA recipe of dexbotic's LiberoLora.md uses 5e-4.
    # --decay: over that many steps instead (a run longer than 30 000 at the low end for the rest)
    peak = optimizer.CosineDecaySchedule().peak_lr if lr is None else lr
    schedule = {} if lr is None and decay is None else {"lr_schedule": optimizer.CosineDecaySchedule(
        peak_lr=peak, decay_lr=peak / 10, **({} if decay is None else {"decay_steps": decay}))}
    for v in VARIANTS.values():
        @dataclasses.dataclass(frozen=True)
        class H2DRackData(C.DataConfigFactory):
            delta: bool = False
            tactile: bool = False
            noise: bool = False
            rack: bool = False
            overlay: str | None = None

            def create(self, assets_dirs, model_config):
                repack = T.Group(inputs=[T.RepackTransform({
                    "observation/exterior_image_1_left": "exterior_image_1_left",
                    "observation/wrist_image_left": "wrist_image_left",
                    "observation/joint_position": "joint_position",
                    "observation/gripper_position": "gripper_position",
                    "actions": "actions", "prompt": "prompt",
                    **({"observation/tactile": "tactile"} if self.tactile else {}),
                    **({"observation/exterior_image_2_left": "exterior_image_2_left"} if self.rack else {}),
                    **({"episode_index": "episode_index", "frame_index": "frame_index"} if self.overlay else {})})])
                inputs = [TouchInputs(model_type=model_config.model_type, noise=self.noise, rack=self.rack,
                                      overlay=self.overlay) if self.tactile
                          else droid_policy.DroidInputs(model_type=model_config.model_type)]
                outputs = [droid_policy.DroidOutputs()]
                if self.delta:  # arm joints as delta to the state, gripper absolute (openpi's ALOHA / DROID position recipes)
                    mask = T.make_bool_mask(7, -1)
                    inputs, outputs = [*inputs, T.DeltaActions(mask)], [T.AbsoluteActions(mask), *outputs]
                data = T.Group(inputs=inputs, outputs=outputs)
                return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                           data_transforms=data, model_transforms=C.ModelTransformFactory()(model_config))

        model = pi0_config.Pi0Config(pi05=True, action_horizon=v["horizon"], paligemma_variant="gemma_2b_lora",
                                     action_expert_variant="gemma_300m_lora")
        C._CONFIGS_DICT[v["config"]] = C.TrainConfig(  # noqa: SLF001 - openpi has no public registry
            name=v["config"], model=model,
            data=H2DRackData(repo_id=v["repo_id"], base_config=C.DataConfig(prompt_from_task=True), delta=v["delta"],
                             tactile="tactile" in v, noise=v.get("noise", False), rack="rack" in v,
                             overlay=str(WORK / v["overlay"]) if "overlay" in v else None),
            weight_loader=weight_loaders.CheckpointWeightLoader(v["weights"]),
            freeze_filter=model.get_freeze_filter(), ema_decay=None,
            num_train_steps=steps, batch_size=batch, num_workers=8,
            assets_base_dir=str(WORK / "openpi_assets"), checkpoint_base_dir=str(WORK / "openpi_checkpoints"),
            save_interval=2000, keep_period=keep, log_interval=50, wandb_enabled=False, **schedule)


def convert(demos: list[pathlib.Path], variant: dict, holdout: int = 0) -> None:
    """`demos`: one or more directories of episodes. `holdout`: the last kept episodes of the
    first directory stay out of the dataset (offline checks of checkpoints)."""
    import numpy as np
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = HF_LEROBOT_HOME / variant["repo_id"]
    if out.exists():
        shutil.rmtree(out)
    image = {"dtype": "image", "shape": (180, 320, 3), "names": ["height", "width", "channel"]}
    sizes = variant.get("images", {})  # v12: the two cameras' own sizes
    dataset = LeRobotDataset.create(
        repo_id=variant["repo_id"], robot_type="h2d_dex5", fps=15, image_writer_threads=10, image_writer_processes=5,
        features={**{k: image | {"shape": (*sizes[k], 3)} if k in sizes else image for k in ("exterior_image_1_left", "wrist_image_left")},
                  "joint_position": {"dtype": "float32", "shape": (7,), "names": ["joint_position"]},
                  "gripper_position": {"dtype": "float32", "shape": (1,), "names": ["gripper_position"]},
                  "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]},
                  **({"tactile": {"dtype": "float32", "shape": (variant["tactile"],), "names": ["tactile"]}}
                     if "tactile" in variant else {}),
                  **({"exterior_image_2_left": image | {"shape": (variant["rack"], variant["rack"], 3)}}
                     if "rack" in variant else {})})
    kept = []  # (directory, episode)
    for n, directory in enumerate(demos):
        here = [r for r in map(json.loads, (directory / "episodes.jsonl").read_text().splitlines()) if r.get("kept")]
        if holdout and n == 0:
            (WORK / f"holdout_{variant['repo_id'].replace('/', '_')}.json").write_text(json.dumps([r["index"] for r in here[-holdout:]]))
            here = here[:-holdout]
        kept += [(directory, r) for r in here]
        print(f"{directory}: {len(here)} episodes", flush=True)
    speckled = []  # (directory, index, per mille) left out by the variant's max_speckle
    for directory, r in kept:
        with np.load(directory / f"episode_{r['index']:04d}.npz") as npz:  # read each array once: npz decompresses per access
            task = str(npz["prompt"])
            ep = {k: npz[k] for k in ("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position",
                                      *(["tactile"] if "tactile" in variant else []),
                                      *(["exterior_image_2_left"] if "rack" in variant else []))}
            ep["actions"], velocity = npz[variant["key"]], npz["actions"]
        if "max_speckle" in variant and (dots := speckle(ep["exterior_image_1_left"][0])) > variant["max_speckle"]:
            speckled.append([str(directory), r["index"], round(dots, 2)])
            continue
        for i in np.flatnonzero(moving(velocity)):
            dataset.add_frame({k: v[i] for k, v in ep.items()} | {"task": task})
        dataset.save_episode()
    if "max_speckle" in variant:
        (WORK / f"speckled_{variant['repo_id'].replace('/', '_')}.json").write_text(json.dumps(speckled))
        print(f"speckled, left out: {len(speckled)} of {len(kept)}", flush=True)
    print(f"RESULT {{\"episodes\": {len(kept) - len(speckled)}, \"frames\": {dataset.num_frames}}}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["convert", "norm_stats", "train", "serve"])
    parser.add_argument("demos", nargs="*", type=pathlib.Path, help="convert: one or more directories of episodes")
    parser.add_argument("--exp-name", default="lora_v1")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--step", type=int, help="checkpoint to serve")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--actions", choices=list(VARIANTS), default="velocity")
    parser.add_argument("--keep", type=int, default=2000, help="keep every n-th step's checkpoint")
    parser.add_argument("--holdout", type=int, default=0, help="convert: last n kept episodes of the first directory left out")
    parser.add_argument("--lr", type=float, help="train: peak learning rate (openpi's default: 2.5e-5); the same on --resume")
    parser.add_argument("--decay", type=int, help="train: steps of the cosine decay (openpi's default: 30 000); the same on --resume")
    parser.add_argument("--init", help="train: start from these params (a checkpoint's params directory, LoRA included) "
                                       "instead of the variant's base weights, with a fresh optimizer and schedule")
    args = parser.parse_args()
    variant = VARIANTS[args.actions]
    CONFIG = variant["config"]
    if args.command == "convert":
        if "overlay" in variant:  # convert would delete and rewrite the dataset it shares
            sys.exit(f"{args.actions} has no dataset of its own: it reads {variant['repo_id']}, see overlay_table.py")
        return convert(args.demos, variant, args.holdout)
    register(args.steps, args.batch, args.keep, args.lr, args.decay)
    sys.path.insert(0, "/app")
    if args.command == "norm_stats":
        from scripts import compute_norm_stats

        compute_norm_stats.main(CONFIG)
        if "tactile" in variant:  # the touch dims: already in 0 .. 1, an identity range instead of quantiles
            path = WORK / "openpi_assets" / CONFIG / variant["repo_id"] / "norm_stats.json"
            stats = json.loads(path.read_text())
            state = stats["norm_stats"]["state"]
            n = len(state["q01"])
            for i in range(n - variant["tactile"], n):
                state["q01"][i], state["q99"][i], state["mean"][i], state["std"][i] = 0.0, 1.0, 0.5, 0.5
            path.write_text(json.dumps(stats, indent=2))
        return None
    if args.command == "train":
        from openpi.training import config as C

        from scripts import train

        cfg = dataclasses.replace(C.get_config(CONFIG), exp_name=args.exp_name, resume=args.resume,
                                  overwrite=not args.resume)
        if args.init:  # e.g. v9 continued at a lower learning rate: the run's own steps and schedule from 0
            from openpi.training import weight_loaders

            cfg = dataclasses.replace(cfg, weight_loader=weight_loaders.CheckpointWeightLoader(args.init))
        return train.main(cfg)
    ckpt = WORK / "openpi_checkpoints" / CONFIG / args.exp_name / str(args.step)
    sys.argv = ["serve_policy.py", "policy:checkpoint", f"--policy.config={CONFIG}", f"--policy.dir={ckpt}"]
    runpy.run_path("/app/scripts/serve_policy.py", run_name="__main__")


if __name__ == "__main__":
    sys.exit(main())
