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
| Gymnasium environments: pick and place at a table; navigation in a room | `src/h2d_skill/env.py` |
| Base response to velocity commands (Unitree's G1-D identification) | `src/h2d_skill/base.py` |
| Navigation expert (A* on an occupancy grid, pure pursuit, straight approach) | `src/h2d_skill/navigation.py` |
| Scripted expert (Cartesian waypoints + damped least-squares IK) | `src/h2d_skill/expert.py`, `ik.py` |
| Demonstrations → LeRobotDataset v3 | `scripts/collect_demos.py` |
| π0.5 fine-tuning | `scripts/train_pi05.sh` |
| Closed-loop evaluation of a checkpoint | `scripts/eval_policy.py` |
| Mouse-and-keyboard teleoperation in the MuJoCo viewer | `scripts/teleop.py`, `src/h2d_skill/teleop.py` |

## Robot and interface

H2-D is a wheeled dual-arm robot: two 7-DoF arms, a lifting and pitching waist, a 2-DoF
head and a two-wheel base. Unitree publishes it with Dex1 grippers; here they are replaced
by the Dex3-1 hands that Unitree publishes separately (7 DoF each).

- **State and action, 30-dim**: `[left arm (7), right arm (7), left hand (7), right hand (7),
  base forward speed, base turn rate]`. Arm and hand entries are absolute joint positions
  in rad; the base entries are velocities in the robot frame (m/s, rad/s), commanded in the
  action and measured in the state. Hand joints follow the
  Dex3-1 motor order of the real hands (Unitree `xr_teleoperate`), which differs by side:
  left thumb 0-2, middle 0-1, index 0-1; right thumb 0-2, index 0-1, middle 0-1.
- **Cameras**: `head`, `wrist_left`, `wrist_right`, 240×320, 30 Hz.
- **Held fixed**: waist and head.
- **Tasks** (`--task`, same interface for both, so one policy can learn both):
  - `pick_place`: the can spawns on the left or right side of the table and the arm on that
    side moves it to the target. Success: the can stands on the target and the hand has
    let go.
  - `navigate`: a 6 × 6 m room with four box obstacles and the table against a wall, all
    placed at random. Success: the base stops within 10 cm and 10° of the pose in front of
    the table, the same pose `pick_place` starts from, so the two can be chained.

### Physics

Taken from Unitree:

| What | Value | Source |
|---|---|---|
| Arm PD gains | shoulder and elbow kp 140, kd 3; wrist kp 50, kd 2 | `xr_teleoperate`, `H2_ArmController` |
| Dex3-1 PD gains | kp 1.5, kd 0.2 | `xr_teleoperate`, `Dex3_1_Controller` |
| Joint damping, armature, friction loss | 0.05, 0.01, 0.2 on every joint except the friction loss of the fingers | `unitree_mujoco` (generic values used for G1 and H2, not measured) |
| Torque limits, joint ranges, masses, inertias | as in the URDFs | `unitree_ros` |
| Gravity compensation of the arms | ideal (`gravcomp`) | stands in for the RNEA feed-forward that `xr_teleoperate` sends |
| Base response: dead time 0.14 s / 0.10 s, acceleration 0.35 m/s², deceleration 1.2 m/s² | identified on a real **G1-D** | `unitree_sim_isaaclab`, `robots/sysid/g1d.py` (no H2-D data is published) |
| Base top speed 1.5 m/s | | Unitree H2-D product page |

Unitree publishes no measured joint friction for H2, H2-D or Dex3; that needs an
identification on the robot.

Chosen for this prototype:

- friction loss of the finger joints 0.02 Nm instead of 0.2 (the generic value is meant for
  the large arm and leg motors);
- stiffer contact between fingers and can (`solref` 0.005 s instead of MuJoCo's 0.02 s):
  with the default the can crept out of the grasp when the arm moved fast;
- the base drives through planar joints (x, y, yaw) with velocity servos, as a
  differential drive with no sideways motion; wheels spin to match but do not touch the
  floor, so slip and traction are not modelled; top turn rate 1.5 rad/s;
- the Dex3 mount on the H2-D wrist (the Dex1 flange, with the lateral offset used on the G1);
- stiff PD on the joints held still (waist, head) and on nothing else;
- camera positions and fields of view;
- link collision shapes are the convex hulls of the URDF meshes and touch only the scene
  (table, can), never each other;
- `base_link.stl` was decimated from 287k to 100k faces (MuJoCo accepts at most 200k).

## Teleoperation

To get a feel for the physics before collecting data, drive the robot yourself
(needs a display):

```bash
uv run python scripts/teleop.py                    # at the table
uv run python scripts/teleop.py --task navigate    # in the room
```

Insert cycles the active part, marked `>` in the overlay: left arm, right arm, base.

| Key | Arm | Base |
|---|---|---|
| arrows | move the target forward / back / left / right by 1 cm | up/down: speed ±0.1 m/s; left/right: turn ±0.2 rad/s |
| Page Up / Page Down | move the target up / down by 1 cm | |
| Home / End | close / open the hand by a quarter | stop |
| F9 / F10 | roll the wrist by 10 degrees | |
| F8 | put the targets back on the hands | |
| Delete | new random scene | new random scene |
| Space | pause | pause |

The hand targets move with the base, so the arms keep their pose while driving.

With the mouse, double-click the blue (left) or orange (right) sphere, then Ctrl +
right-drag moves it in the view plane and Ctrl + left-drag rotates it. The overlay shows
finger tracking error, grip force on the can and whether the target is reachable; the
strip at the bottom shows the three policy cameras. F toggles the contact-force arrows.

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

1. **Collect demonstrations** (about 7 s per pick-and-place episode on a laptop GPU):

   ```bash
   MUJOCO_GL=egl uv run python scripts/collect_demos.py --episodes 150
   MUJOCO_GL=egl uv run python scripts/collect_demos.py --task navigate --episodes 150
   ```

   Navigation episodes in which the robot touches a wall, an obstacle or the table are
   discarded.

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

Checked on a laptop (RTX 5070, 8 GB) with MuJoCo 4.0.1 and LeRobot 0.7.0, with the
Unitree gains above:

- the scripted expert succeeds in 60 of 60 episodes (arm tracking error median 0.02 rad;
  finger error median 0.2 rad, the fingers stopped by the can short of the closed posture);
- a scripted grasp holds while the arm shakes the can by ±5 cm at 0.4 m/s: the can moves
  0.5 cm in the hand;
- the navigation expert reaches the table in 60 of 60 random rooms, with no contact with
  walls or obstacles (about 15 s per episode);
- teleoperation runs in real time (about 2 ms per 33 ms control period).

Earlier, with stiffer hand-picked gains, a π0.5 fine-tuning (`MODE=expert`, batch 4) ran
on an RTX 5090 at about 1.9 steps/s using about 13 GB, and at 2,500 steps succeeded in 2 of
3 evaluation episodes. That run was stopped: dataset and policy have to be regenerated
with the current physics.

Not done yet:

- dataset and π0.5 training with the current physics, for either task;
- a chained task (drive to the table, then pick and place);
- navigation from on-board sensors: the expert uses the true map and pose, and the
  policy sees only the cameras and the base speed;
- `MODE=lora` has not been run;
- waist (lift) and head are not part of the action space.

To watch a training, `scripts/watch_checkpoints.sh RUN_DIR` evaluates each new checkpoint
and saves head-camera videos under `RUN_DIR/eval/`.

## Existing navigation stacks

Checked on 2026-11-29: Unitree publishes no navigation stack (mapping, localisation,
planner) for H2-D, G1-D or R1-D. Its Isaac simulation has G1-D with a wheeled base but no
navigation task. ROS 2 Nav2 can run on MuJoCo through `mujoco_ros2_control`, or on Isaac
Sim, but it expects a lidar or depth sensor, odometry and a localisation stack: worth it
when navigating from on-board sensors, too heavy for generating demonstrations. π0.5 was
trained with base velocities (linear and angular) in its action vector, which is the
convention followed here.

## Assets and licence

`src/h2d_skill/assets/h2d` and `assets/dex3_1` come from
[unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (commit
`ed38038`), BSD 3-Clause; the licence text is next to each copy.
