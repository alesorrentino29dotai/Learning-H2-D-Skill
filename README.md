# Learning-H2-D-Skill

**Prototype.** Fine-tuning the π0.5 vision-language-action model on a simulated
[Unitree H2-D](https://www.unitree.com/H2-D/) with Dex3-1 hands, using MuJoCo and
[LeRobot](https://github.com/huggingface/lerobot). Throwaway research code: the simulation
has not been validated against the real robot and all data is synthetic.

![Scene overview and the three policy cameras](docs/preview.png)

## What is here

| Piece | Where |
|---|---|
| Robot model: Unitree URDF + Dex3-1 hands, actuators, cameras, scene | `src/h2d_skill/model.py` |
| Gymnasium environment (pick the red can, place it on the green target) | `src/h2d_skill/env.py` |
| Scripted expert (Cartesian waypoints + damped least-squares IK) | `src/h2d_skill/expert.py`, `ik.py` |
| Demonstrations → LeRobotDataset v3 | `scripts/collect_demos.py` |
| π0.5 fine-tuning | `scripts/train_pi05.sh` |
| Closed-loop evaluation of a checkpoint | `scripts/eval_policy.py` |

## Robot and interface

H2-D is a wheeled dual-arm robot: two 7-DoF arms, a lifting and pitching waist, a 2-DoF
head and a two-wheel base. Unitree publishes it with Dex1 grippers; here they are replaced
by the Dex3-1 hands that Unitree publishes separately (7 DoF each).

- **State and action, 28-dim**, joint positions in rad, absolute targets:
  `[left arm (7), right arm (7), left hand (7), right hand (7)]`, hand joints in the order
  of the Unitree URDF (thumb 0-2, middle 0-1, index 0-1).
- **Cameras**: `head`, `wrist_left`, `wrist_right`, 240×320, 30 Hz.
- **Held fixed in this task**: wheels, waist, head. The base is not driven yet.
- **Task**: the can spawns on the left or right side of the table and the arm on that side
  moves it to the target. Success means the can stands on the target and the hand has let go.

Things chosen for this prototype, not taken from Unitree:

- the Dex3 mount on the H2-D wrist (the Dex1 flange, with the lateral offset used on the G1);
- actuator gains, and gravity compensation on every robot body;
- camera positions and fields of view;
- `base_link.stl` was decimated from 287k to 100k faces (MuJoCo accepts at most 200k).

## Setup

Python 3.12 through [uv](https://docs.astral.sh/uv/). The simulation alone is light:

```bash
uv sync --extra dev
MUJOCO_GL=egl uv run pytest
MUJOCO_GL=egl uv run python scripts/render_preview.py --out preview.mp4
```

Dataset, training and evaluation need LeRobot and PyTorch:

```bash
uv sync --extra dev --extra lerobot
```

## Pipeline

1. **Collect demonstrations** (about 7 s per episode on a laptop GPU):

   ```bash
   MUJOCO_GL=egl uv run python scripts/collect_demos.py --episodes 150
   ```

2. **Fine-tune π0.5** on a GPU with at least 16 GB (24 GB to evaluate alongside). The base checkpoint is
   `lerobot/pi05_base`; its tokenizer comes from the gated `google/paligemma-3b-pt-224`
   repository, so accept its terms and run `hf auth login` first.

   ```bash
   ./scripts/train_pi05.sh              # action expert only
   MODE=lora ./scripts/train_pi05.sh    # LoRA adapters
   ```

3. **Evaluate in closed loop**, on seeds that the dataset did not use:

   ```bash
   MUJOCO_GL=egl uv run python scripts/eval_policy.py \
       --policy outputs/pi05_h2d_expert/checkpoints/last/pretrained_model \
       --episodes 50 --video-dir outputs/eval_videos
   ```

## Status

Checked on a laptop (RTX 5070, 8 GB) with MuJoCo 4.0.1 and LeRobot 0.7.0:

- the scripted expert succeeds in 60 of 60 episodes;
- dataset recording, `lerobot-train` and `eval_policy.py` run end to end with a small ACT
  policy (a 100-step smoke run, which is not expected to solve the task).

- π0.5 fine-tuning (`MODE=expert`, batch size 4) runs on an RTX 5090 at about 1.9 steps/s
  using about 13 GB; evaluating a checkpoint next to it needs about 10 GB more.

Not done yet:

- no success rate for a trained π0.5 policy yet;
- `MODE=lora` has not been run;
- mobile base, waist and head are not part of the action space.

To watch a training, `scripts/watch_checkpoints.sh RUN_DIR` evaluates each new checkpoint
and saves head-camera videos under `RUN_DIR/eval/`.

## Assets and licence

`src/h2d_skill/assets/h2d` and `assets/dex3_1` come from
[unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (commit
`ed38038`), BSD 3-Clause; the licence text is next to each copy.
