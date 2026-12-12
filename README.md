# Learning-H2-D-Skill

**Prototype.** Fine-tuning the π0.5 vision-language-action model on a simulated
[Unitree H2-D](https://www.unitree.com/H2-D/) with Dex3-1 hands, using MuJoCo and
[LeRobot](https://github.com/huggingface/lerobot). Throwaway research code: the simulation
has not been validated against the real robot and all data is synthetic.

![Simulation render: the H2-D in the navigation room, with the planned path to the table](docs/preview.png)

## Gallery

All images are renders of the MuJoCo simulation (scripted experts, synthetic data), not
recordings of the real robot. Regenerate them with `MUJOCO_GL=egl uv run python scripts/make_media.py`.

| | |
|---|---|
| ![Pick and place](docs/media/pick_place.gif) | ![Navigation](docs/media/navigation.gif) |
| Simulation render: scripted pick-and-place episode, external view. | Simulation render: scripted navigation episode at 2x speed; top view with the A* path (blue) and the driven track (orange), next to the head camera. |

![An agent fetches a can from the shelf and delivers it to the table](docs/media/opus_fetch.png)

Simulation render: the `fetch` task driven by a Claude Opus agent through the tools of
[integrations/unitree_robotskills](integrations/unitree_robotskills/README.md). It finds the
shelf, lowers the lift, grasps the can, drives across the room and stands it on the target
(one run, room 0; [video at 4x](docs/media/opus_fetch_4x.mp4)). Outside view next to the
head camera.

![Occupancy map](docs/media/slam_map.png)

The map slam_toolbox built from the simulated chassis lidar while Nav2 drove the robot (room 4).

![Policy cameras at the grasp](docs/media/pick_place_cameras.png)

Simulation render: the three policy cameras (`head`, `wrist_left`, `wrist_right`) as the can leaves the table.

![Chassis sensors](docs/media/chassis_sensors.png)

Simulation render: simulated lidar scan over the room layout, and colour and depth images of the chassis camera.

![Deployment simulation](docs/media/deploy_perturbation.png)

Simulation render: head camera under nominal conditions and under the `combined` perturbation of the deployment simulation (dimmer light, shifted camera, pixel noise).

## What is here

Three layers and a validation suite; see [docs/architecture.md](docs/architecture.md).

| Layer | Where | ROS |
|---|---|---|
| Shared physics: robot model, base response, sensors | `src/h2d_skill/sim/` | no |
| **Training**: Gymnasium environments, scripted experts, teleoperation, dataset recording | `src/h2d_skill/training/`, `scripts/` | no |
| **Robot contract**: what a policy sees and commands | `src/h2d_skill/deploy/contract.py` | names only |
| **Deployment simulation** (sim2sim): perturbed physics, noise, latency | `src/h2d_skill/deploy/` | no |
| ROS 2 front end of the simulation: Nav2, SLAM, RViz | `ros/` | yes (Docker) |
| **V&V**: scenarios, thresholds, reports | `src/h2d_skill/vv/` | no |
| Unitree RobotSkills navigation agent on the simulation (MCP) | `integrations/unitree_robotskills/` | no |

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
  - `fetch`: the can stands on the low board of a shelf, out of reach unless the lift column
    is lowered, and has to end on the target on the table across the room. No scripted
    expert yet; driven by an agent or by teleoperation.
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

## Dex5 hands with tactile sensing

`build_model(..., hands="dex5")` mounts Unitree Dex5-1 hands instead of the Dex3-1
(`src/h2d_skill/sim/dex5.py`). Taken from Unitree: the URDFs of both hands (`unitree_ros`,
`dex5_1`), joint ranges, the 0.93 Nm torque limit, 16 driven joints out of 20, and the 94
pressure sensors of the Dex5-1P with their layout (palm 2x5; tip and pad of each finger 2x3;
root of four fingers 2x3) and 10 g to 2500 g range. Each sensor is a MuJoCo touch sensor on a
patch of the link surface; `dex5.Tactile` reads the 94 forces in newtons, clipped to that range.

Assumed, because Unitree does not publish them: which joint is coupled and its ratio (the
distal joint of each finger follows the middle one in proportion to their ranges), PD gains
(the Dex3 ones), joint damping and friction, the mount on the H2-D wrist, the exact place of
each sensor, and the mapping of the 94 values onto the SDK's `HandState_` message. The
right-hand URDF gives a torque limit of 0 for fingers 2 to 5; the left hand's value is used.

![Dex5 power grasp](docs/media/dex5_grasp.png)

Simulation render: a scripted power grasp with the right Dex5 lifts the can upright; 10
sensors on palm and fingertips read 64 N in total. Policies, datasets and the V&V suite still
use the Dex3 hands.

The same robot runs in Isaac Sim 6.0.1 as the second simulator: see [isaac/README.md](isaac/README.md).

## Deployment simulation and V&V

A policy is trained in the training environments and judged somewhere else: the deployment
simulation runs the same tasks with physics, sensors and timing that differ from training
(`deploy/perturbations.py`: friction, servo gains, joint friction, can mass, lighting,
camera position, sensor noise, latency, base response).

```bash
MUJOCO_GL=egl uv run python -m h2d_skill.vv.run --policy expert --suite smoke   # under a minute
MUJOCO_GL=egl uv run python -m h2d_skill.vv.run --policy expert --suite full    # 520 episodes
MUJOCO_GL=egl uv run --extra lerobot python -m h2d_skill.vv.run \
    --policy outputs/pi05_h2d_expert/checkpoints/last/pretrained_model --suite full
```

Each run writes `reports/vv/<run>/report.md` and `results.json`: success rate per task and
condition against a threshold, navigation collisions, the failed episodes, and the
provenance (commit, checkpoint digest, hashes of the suite and of the simulation
parameters, package versions). The exit code is 0 only if every condition passes.

- Validation scenes use seeds from 100000 on; `collect_demos.py` refuses those seeds.
- A run in which the simulation diverges is reported as invalid, not as a policy failure.
- `--policy expert` runs the scripted experts: they read the true simulator state, so they
  are a reference for the task and a check of the simulation, not a deployable policy.
- The thresholds (90% nominal, 75% for one perturbation, 60% combined; no navigation
  collision in nominal conditions) are provisional.

## ROS 2: Nav2 and SLAM

The same simulation behind ROS 2 topics, with the chassis sensors Unitree lists for the
H2-D Flagship: one lidar, one depth camera, two ultrasonic and two collision sensors, plus
the head camera and an IMU. Unitree publishes neither their models nor their positions, so
`sim/sensors.py` and `sim/model.py` mark both as assumptions (a planar 270° lidar low at the
front of the base). Topic names are the Nav2 defaults, to remap on the real robot.

```bash
./ros/run.sh            # builds the image, then simulation + slam_toolbox + Nav2 + RViz
./ros/run.sh seed:=3    # another room
```

It needs Docker with the NVIDIA runtime and a display; ROS 2 Jazzy runs in the container
(Ubuntu 24.04), whatever the host. In RViz use **Nav2 Goal** to send the robot somewhere:
slam_toolbox builds the map as it drives. From a second terminal:

```bash
docker exec -it $(docker ps -qf ancestor=h2d-ros) bash -c \
    "source /opt/ros/jazzy/setup.bash && python3 /opt/h2d/ros/send_goal.py --x 1.5 --y -1.3 --yaw -1.57"
```

Checked: Nav2 (MPPI, differential drive) reaches a goal 2.3 m away around the obstacles
without touching anything, and slam_toolbox maps the room. Known limits: the planar lidar
sees the table legs but not its top (the depth camera covers that in the costmaps); arms
and hands are not exposed over ROS yet; `ros/config/nav2.yaml` is generated by
`ros/config/make_config.py` from the Nav2 defaults.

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

- the deployment simulation and the V&V suite run end to end with the scripted experts;
- ROS 2 Jazzy with slam_toolbox and Nav2 drives the simulated robot (see above).

Not done yet:

- dataset and π0.5 training with the current physics, for either task;
- arms, hands and policy execution over ROS (the deployment program for the real robot);
- a second physics engine for sim2sim (Isaac Sim), asynchronous action-chunk execution;
- a chained task (drive to the table, then pick and place);
- navigation from on-board sensors: the expert uses the true map and pose, and the
  policy sees only the cameras and the base speed;
- `MODE=lora` has not been run;
- waist (lift) and head are not part of the action space.

To watch a training, `scripts/watch_checkpoints.sh RUN_DIR` evaluates each new checkpoint
and saves head-camera videos under `RUN_DIR/eval/`.

## Related Unitree software

Checked on 2026-11-29.

- **Navigation stack**: Unitree publishes none (mapping, localisation, planner) for H2-D.
  Its Isaac simulation has the wheeled G1-D but no navigation task.
- **Real sensors of other wheeled Unitree robots** (from `unitree_robotskills`): G1-D uses a
  SLAMWARE lidar with on-board SLAM and an `agv` RPC service for the base; R1-D uses
  `cmd_vel` and a Livox Mid-360 at the front of the base. Which of the two H2-D follows is
  not published.
- **[UnifoLM-WLA](https://github.com/unitreerobotics/unifolm-wla)**: Unitree's 6B-parameter
  model (Apache-2.0, base weights and fine-tuning code released 2026-09-28, fine-tuning on a
  24 GB GPU). Its action space has end-effector poses, base velocity, height and waist,
  which suits H2-D, but only the Dex1 gripper and 6-value five-finger hands: no Dex3. A
  candidate to compare with π0.5 through the same V&V suite, with an adapter from
  end-effector poses to joints.
- **[unitree_robotskills](https://github.com/unitreerobotics/unitree_robotskills)**: skills
  for LLM agents (Apache-2.0) on G1-D, R1-D and R1-7a: an agent sees camera frames and calls
  bounded robot tools. No H2-D. Its navigation skill documents how to port it: a base driver
  (`send_command(vx, vy, vyaw)`, `get_pose()`), a camera stream and a lidar scan, all of
  which this simulation provides: see
  [integrations/unitree_robotskills](integrations/unitree_robotskills/README.md), where
  Unitree's navigation server runs unchanged on the simulated H2-D.

## Assets and licence

`src/h2d_skill/assets/h2d` and `assets/dex3_1` come from
[unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (commit
`ed38038`), BSD 3-Clause; the licence text is next to each copy.
