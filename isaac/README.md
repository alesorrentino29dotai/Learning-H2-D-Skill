# H2-D with Dex5 hands in Isaac Sim

Second simulator for the sim2sim checks: the same robot as `build_model(hands="dex5")` in
MuJoCo, converted to USD and run in Isaac Sim 6.0.1 (container `nvcr.io/nvidia/isaac-sim:6.0.1`,
tested on the RTX 5090 of `rbsn-ws` with NVIDIA driver 580.159, older than the 595 the release
notes ask for).

| File | What it does | Runs in |
|---|---|---|
| `export_urdf.py` | One URDF of H2-D + both Dex5-1 hands, `mimic` on the coupled joints; checked against the MuJoCo model | this repo (`uv run`) |
| `import_usd.py` | URDF -> USD with Isaac's importer, MuJoCo PD gains, then three fixes (below) | Isaac Sim |
| `check_robot.py` | Loads the USD, holds the pose, closes both hands, prints one `RESULT` JSON line | Isaac Sim |
| `check_tactile.py` | The 94 Dex5 pressure sensors of a hand; closes the right hand on a fixed cylinder and reports the force per sensor region | Isaac Sim |
| `tactile_probe_mujoco.py` | The same tactile check in MuJoCo, for comparison | this repo |
| `hand_postures.py` | Exports from the MuJoCo model what the Isaac scripts need: hand postures, couplings, sensor boxes, the probe | this repo |
| `grasp_mujoco.py` | Closed-loop grasp (`sim/grasp_control.py`) of a tube or the can in MuJoCo; writes the scene for Isaac | this repo |
| `grasp_isaac.py` | The same controller on the same scene in Isaac Sim | Isaac Sim |
| `diagnose.py` | Steps the robot and reports where the state first becomes non-finite | Isaac Sim |

## Running it

```bash
uv run python isaac/export_urdf.py isaac/build/h2d_dex5        # writes the URDF + meshes
uv run python isaac/hand_postures.py isaac/build/hand_postures.json  # postures, sensors, probe
rsync -az isaac/ rbsn-ws:h2d/isaac_work/isaac/
ssh rbsn-ws
cd ~/h2d/isaac_work && mkdir -p usd && chmod 777 usd           # the container does not run as root
R="docker run --rm --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network none \
   -v $PWD:/work --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1"
$R /work/isaac/import_usd.py /work/isaac/build/h2d_dex5/h2d_dex5.urdf /work/usd
$R /work/isaac/check_robot.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json
$R /work/isaac/check_tactile.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json
```

`ACCEPT_EULA=Y` accepts the NVIDIA Isaac Sim licence. `--entrypoint` matters: the image's
default entrypoint starts the streaming app and ignores the script. `--network none` keeps the
container offline (its telemetry and asset hub then just log warnings).

## Fixes applied after the import, and why

1. **Coupled finger joints lose their drive.** The real Dex5-1 has 20 joints and 16 motors:
   the distal joint of each long finger is moved by a linkage. The importer puts a drive on
   every joint, and a drive fighting the `mimic` constraint made the simulation diverge within
   30 steps.
2. **Gravity off on every link, hands included**, as `gravcomp` does in MuJoCo (Unitree's own
   Isaac configuration does it for the body): it stands in for the arm controller's gravity
   feed-forward, which also carries the 1 kg Dex5 hand. Without it the hand's weight sags the
   grasp point by 2 cm, too much for a 13 mm tube.
3. **The robot never sleeps** (sleep threshold 0). Weightless links resting against an object
   fall asleep in PhysX, and a sleeping body reports no contacts to the tactile sensors.
4. **Armature 0.01 on every joint**, the generic unitree_mujoco value the MuJoCo model uses.
   Without it the 4 g finger links made PhysX diverge as soon as the fingers moved.
5. **Finger friction 1.5, combined by taking the larger value**, as MuJoCo does. PhysX would
   otherwise average with its default of 0.5.
6. **Convex decomposition for the hand meshes** instead of one convex hull per link: the hull
   of the palm fills its hollow, where a 13 mm tube has to sit.

## Checked (2026-12-12)

| | Isaac Sim 6.0.1 | MuJoCo 4.0.1 |
|---|---|---|
| Joints | 60 | 60 |
| Holding the home pose 2 s, worst joint | 0.000 rad | |
| Closing both hands 2 s, worst driven joint | 0.002 rad | 0.031 rad |
| Coupled joints vs leader x ratio | 0.000 rad | 0.000 rad |
| Speed, one robot, 600 Hz | about 0.1 x real time (CPU pipeline) | about 25 x real time |

## Tactile sensors

The 94 sensors per hand are the same boxes in both simulators (exported from `sim/dex5.py`):
centre, orientation and size on the surface of their link. In MuJoCo each box is a touch
sensor. In Isaac the contacts come from PhysX's own contact report: each sensing link (palm,
and tip, pad and root of the fingers) reports its contact points, and each point's normal
force, |impulse . normal| / dt, goes to the box it falls in.

Isaac's contact sensor (`isaacsim.sensors.experimental.physics`) is not used: with the fingers
pressing on the probe it listed the contacts but with zero impulses (about 1 N in all), and it
saw no contact at all under a 0.1 kg box resting on the ground. PhysX's report for the same
step gives forces that balance the finger joint torques.

Check: the right hand closes for 2 s around a fixed cylinder of the can's size, centred on its
grasp point. Both scripts also print the torque of each finger joint.

| | Isaac Sim 6.0.1 | MuJoCo 4.0.1 |
|---|---|---|
| Normal force, all hand-probe contacts | 51.1 N | 58.3 N |
| Sum of the tactile sensors | 51.1 N | 71.4 N |
| Palm | 27.6 N | 31.0 N |
| Index / middle / ring / little tip | 7.5 / 4.6 / 5.9 / 5.6 N | 11.5 / 4.9 / 10.7 / 13.4 N |
| Finger joint torques, root / middle joint | 0.29 to 0.37 / 0.17 to 0.27 Nm | 0.03 to 0.09 / 0.27 to 0.37 Nm |

Same actuators in both (kp 1.5 Nm/rad, kd 0.1, limit 0.93 Nm), similar torques and similar
contact force. Two differences remain: the fingers load different joints (Isaac the root,
MuJoCo the middle one), and MuJoCo's touch sensors add up to more than its contacts (71.4
against 58.3 N), so some contacts are counted by two neighbouring boxes. Which simulator is
closer to the real Dex5-1P needs a measurement on the hand.

## Same grasp in both simulators

`record_reference.py` runs a scripted right-hand pick in MuJoCo and records the joint targets
every 1/30 s. `replay.py` sends the same targets to the robot in Isaac Sim (600 Hz physics)
and renders the run with RTX from the same camera. Two objects: the 44 mm can (power grasp),
and a loose 13x75 tube standing beside the rack (`tube` grasp in `sim/dex5.py`: fingers curled
round the tube, grasp point `<side>_grasp_tube`, found by a sweep in MuJoCo; it lifts the tube
with the tube placed up to 5 mm off, `tests/test_labware.py`).

| Check (2026-12-12) | MuJoCo | Isaac Sim |
|---|---|---|
| Can lifted, upright at the end (axis z) | 9.8 cm, 0.999 | 9.3 cm, 0.999 |
| Tube lifted, upright at the end | 9.8 cm, 1.000 | **dropped**: tips over as the lift starts |

The tube grasp does not transfer to Isaac this way: the replay is open loop (Isaac gets
MuJoCo's joint targets and does not see where the tube is), and the result flips with small
changes. The closed-loop controller below does transfer.

## Closed-loop grasp, the same controller in both simulators

`src/h2d_skill/sim/grasp_control.py`, modelled on how Unitree drives the H2-D in its own
simulator (unitree_sim_isaaclab) and on the real robot (xr_teleoperate):
- **Motor commands like `rt/lowcmd`**: every 1/30 s one command per motor, position target,
  kp, kd and feed-forward torque; arm gains of xr_teleoperate's H2_ArmController (140/3,
  wrist 50/2), Dex5 gains of `dex5.PD_GAINS`.
- **Real gravity** on arms and hands in both simulators (MuJoCo: no `gravcomp` on them;
  Isaac: gravity switched back on for their 56 links). The controller compensates it with
  the feed-forward torque from its own model of the robot (`sim/kinematics.py`, numpy, read
  from the URDF), as xr_teleoperate does with Pinocchio. The model matches MuJoCo's link
  poses, Jacobian and gravity torques to 1e-6 (`tests/test_grasp_control.py`).
- **Arm**: inverse kinematics from the measured joints toward a grasp point on the object's
  measured pose (the simulator's pose stands in for perception); before closing, the measured
  grasp point within 3 mm, with an integral correction; if the hand touches the object on the
  way in, it stops there and closes.
- **Hand**: each finger closes until its tactile force (mean over the control period) passes
  0.2 N, then about 0.4 Nm more. Grasp accepted with two fingers and the palm or thumb on the
  other side; otherwise, or if the object stays 2 cm behind the rising hand, it opens and
  tries again (2 attempts).

The same file runs in both: `grasp_mujoco.py` (MuJoCo side: `sim/lowcmd_mujoco.py`) and
`grasp_isaac.py` (Isaac side: drive gains and targets, joint efforts every physics step,
PhysX contact report per finger).

```bash
uv run python isaac/grasp_mujoco.py isaac/build/grasp_tube tube   # also writes scene.json
$R /work/isaac/grasp_isaac.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/h2d_dex5/h2d_dex5.urdf \
   /work/isaac/build/grasp_tube/scene.json /work/out/grasp_tube [dx dy]   # object moved by dx dy
```

| Run (2026-12-12): lift, upright at the end | MuJoCo | Isaac Sim |
|---|---|---|
| Tube where the scene puts it | 9.7 cm, 0.999 | 10.0 cm, 0.968 |
| Tube moved 2 cm in -y | 9.7 cm, 0.999 | 10.0 cm, 0.969 |
| Tube moved -2 cm in x, +2 cm in y | 9.7 cm, 1.000 | 9.9 cm, 0.906 |
| Tube moved 2 cm in +x | 9.7 cm, 0.999 | **fails**: knocked over (2 attempts) |
| Can | 9.8 cm, 0.999 | 9.5 cm, 0.996 |

All first attempts except the failed one. Video: `docs/media/grasp_tube_closed_loop.mp4`
(tube, left MuJoCo, right Isaac RTX).

Open points:
- In both simulators the closing fingers drag the tube about 3 cm toward the palm across the
  table; MuJoCo's grip holds it, Isaac's tilts it (up to 25 degrees) and once knocks it over.
  A grasp point closer to the palm needs a new sweep: moving the hand on until the palm
  touches did not work (the palm does not face the approach direction).
- Closing more slowly (1.5 s instead of 0.8 s) made Isaac worse: the tube slips in the grip
  and the slip check fires.
- Isaac's tactile force from a single physics step is mostly zero impulses with spikes; the
  controller uses the mean over the 20 steps of a control period.

## From one rack hole into another, without touching the other tubes

`grasp_mujoco.py ... rack`: a 13x100 SST tube is taken out of hole (2, 6) of a D13 rack full
of tubes and put into hole (2, 2); neither the hand nor the tube may touch any other tube
(every such contact is recorded, `touched_others`).

**The grasp: a pinch from above.** Thumb and index tips take the cap, the palm down, the
other three fingers straight above the caps (`dex5.PINCH`, `dex5.pinch_hand`,
`model.lowcmd_config(grasp="pinch")`), the hand turned by 35 degrees about the pinch axis
(`dex5.PINCH_ROLL`). Found by sweeps of thumb / index postures, hand headings and turns
against a rack full of 13x100 tubes:
- in a full rack no posture fits: holes are 18 mm apart, caps 15.5 mm wide, so 2.5 mm
  between caps, and a Dex5 finger is about 16 mm wide;
- palm flat, palm and thumb are at the caps' height up to 8 columns behind the fingers: 26
  holes would have to be free among tall tubes (it first seemed 8, because the tubes behind
  were 13x75, 25 mm lower). A tube held between two tips hangs from the pinch axis, so the
  hand can turn about it without moving the tube: at -35 degrees palm and thumb rise above
  the caps and 13 holes must be free, tall tubes or not (`dex5.PINCH_FREE`: 11 for 2 mm at
  rest, 2 more for the thumb coming down). The scene leaves them free around the tube and
  the target hole, every other hole holds a tube;
- the right arm must hold that turned hand from the caps' height to 12 cm above: on a
  0.84 m table with the rack at x = 0.40 m (below).
  Turning the hand flat while lifting was tried: the tube turns with it (friction at the
  tips) and swings into the others.

Controller steps for it (`hand_rot`, `grip`, `pinch_axis` in the config):
- the hand turns on its way and comes down vertically from 5 cm over the cap; it closes when
  both tips touch, following the cap so that the tube stays upright in its hole; thumb and
  index press 0.8 Nm (the motors give 0.93), with the hand's kp 8 instead of 1.5
  (dex5.PD_GAINS, ASSUMED);
- out slowly, up 13 cm (the tube's bottom above the other caps), over the target hole;
- held by two tips the tube swings about the pinch axis like a pendulum: it is straightened
  by turning the hand only about the other axes; once its bottom is in the top plate's hole
  the hand brings the cap over the hole's centre, which turns it upright about its bottom;
  held down through both plates, released 7 mm above the base;
- the grip is force-controlled (a tip under 1.5 N closes further); if both tips lose the
  tube the hand stops and goes up.

MuJoCo's soft contacts let the cap creep along the tips (grip from 5 N to 1 N in a few
seconds while carried, the tube slipped out in 3 runs of 6): `noslip_iterations = 5` in
`model.build_spec` removes it, the grip stays at 4.7 N. Not a property of real fingertips;
Isaac Sim (PhysX) is to be checked.

"In the hole" (`labware.seated`): bottom on the base and the tube's axis inside the square
hole at both plates. With 0.5 mm play a side at two plates 2 cm apart a seated tube leans
up to about 2 degrees and its bottom sits up to 1.5 mm from the centre; the earlier test
(bottom within 1 mm) failed tubes that were in.

| Run (2026-12-12), MuJoCo, 24 random pick -> place pairs over the whole rack, random fill | Result |
|---|---|
| In the hole, no other tube touched by the hand or the tube | 23 / 24 |
| Time | 20-25 s (21 s on average) |
| Axis in the hole / lean | 0.5 mm (the play) / 0.0-1.7 degrees |
| Failed | (2,2) -> (4,9): the corner hole, wrist at its limit, 4 inserts, nothing touched |

Video: `docs/media/rack_pinch_mujoco.mp4` (tube (2,8) to hole (1,2)).

**Isaac Sim** (`grasp_mujoco.py <out> rack r,c r,c` writes the scene.json, with approach,
lift and the tubes not to touch; `grasp_isaac.py` records their contacts from PhysX's report).
What it needed, and what it tells:
- the grip holds at 6 N all along without any no-slip pass: MuJoCo's creep was MuJoCo's;
- PhysX contacts are points, with no torsional friction: the tube swung about the pinch axis
  for 10 s and more while carried and jammed. `TORSION_PATCH` = 5 mm on the cap (a fingertip
  pad) damps it. Chosen, not measured (MEASURE), as are the cap's friction (0.9), the hand's
  kp 8 and MuJoCo's torsional 0.02 m on the hand, probably too much;
- the arm overshot by 4 mm at the end of the descent and the thumb hit a tube: the last
  centimetre is now slow; where the arm cannot hold both, the IK keeps the position
  (rotation weight 0.3: the tube follows the pinch point, not the hand's turn).

**Table lowered to 0.84 m for this scene** (`RACK["table_z"]`; the other scenes keep
`model.TABLE_TOP_Z` = 0.92), rack at x = 0.40. The turned pinch must be held until the
tube's bottom is above the other caps, 12 cm up; at 0.92 m that is beyond the wrist's yaw
range (IK 29 mm / 10 degrees off at the top), the hand tilts and the tube, held rigidly about
the other axes, tilts with it into its diagonal neighbour. At 0.84 m: at most 5 mm / 1.7
degrees, at the top only. Lower, the rack's corners go off (0.77 m: 16 mm).

**Sensitivity** (2026-12-12): one parameter at a time around the chosen values, the
contacts of the hand and of the tube with any other tube recorded.

| Setting | MuJoCo 0.92 m, 6 pairs | MuJoCo 0.84 m, 6 pairs | Isaac 0.92 m, 3 pairs | Isaac 0.84 m, 3 pairs |
|---|---|---|---|---|
| chosen (torsion 0.02 m MuJoCo / 5 mm Isaac, friction 1.5, kp 8) | 6 / 6 clean | 6 / 6 clean | 3 in, 0 clean | 3 in, 2 clean |
| torsion 0.005 m / 2 mm | 6 in, 2 clean | 6 / 6 clean | 3 in, 0 clean | 3 in, 2 clean |
| torsion 0.001 m / none | 6 in, 1 clean | 6 / 6 clean | 1 in, 0 clean | 0 in |
| friction 0.9 | 6 in, 2 clean | 6 / 6 clean | 3 in, 0 clean | 3 in, 2 clean |
| friction 0.5 | 6 in, 2 clean | 6 / 6 clean | 3 in, 0 clean | 3 in, 2 clean |
| hand kp 4 | 6 / 6 clean | 6 / 6 clean | 2 in, 0 clean | 3 in, 1 clean |
| hand kp 12 | 6 in, 3 clean | 6 / 6 clean | 3 in, 1 clean | 3 in, 2 clean |

"in": in the hole; "clean": in the hole, nothing else touched. Friction is the fingertip /
cap pair's (both simulators take the larger of the two materials: the hand's 1.5 decided).
What it tells:
- at 0.92 m the contacts (0.03-0.5 N, the tube against its diagonal neighbour coming out)
  went away in MuJoCo only with high torsional friction and friction: a parameter effect.
  At 0.84 m they are gone in both simulators, for every setting but no torsion in Isaac;
- Isaac needs some torsional friction (PhysX point contacts): without it the hanging tube
  swings and jams, at either height. Any pad does (2 mm as 5 mm);
- left in Isaac at 0.84 m: picking (2,8) the thumb's links hit tube (4,5) or (4,6) while
  closing (4-15 N), in every setting; MuJoCo, same scene, touches nothing. The two
  simulators' collision shapes of the thumb are to be compared.

MuJoCo at 0.84 m, 12 random pairs: 11 clean; (4,8) -> (1,5) failed after 4 inserts.

## pi0.5 on the same task: zero-shot, then LoRA on scripted demonstrations

The task as a policy sees it is in `rack_task.py`, shared by the recorder and the client so
that both build the same scene and speak the same actions. It is DROID's format, the one
openpi's `pi05_droid` checkpoint was trained on:
- images: the scene camera as DROID's exterior camera, a camera following the right hand as
  the wrist camera, 320 x 180 (openpi pads them to 224 x 224);
- state: the 7 joints of the right arm (the H2-D's, not a Franka's) and the closure of the
  thumb-index pinch (0 open .. 1 closed) as the gripper position;
- actions at 15 Hz: 7 joint velocities, integrated into the arm's position targets, and the
  gripper position, which sets the pinch posture. Motors as grasp_control.
- prompt: which tube and which hole, e.g. "take the tube in row 3, column 7 of the rack and
  put it into the empty hole in row 2, column 3" (the image alone does not say which of the
  two free patches is which).

Every episode is drawn by `rack_task.sample_spec`: tube and hole, liquid volumes, rack
position (+-1 cm), scene camera (+-1 cm, +-3 deg), and the contact parameters within the
ranges of the sensitivity runs above (fingertip / cap friction 0.5..1.5, torsional friction
1..20 mm, hand kp 4..12).

**Demonstrations** (`record_pinch_demos.py`, synthetic): the scripted controller, recorded
per policy frame: images and state, then the action that reproduces what the controller
commanded over the frame. Kept only if the tube ends in its hole and nothing else was
touched. 300 episodes (spec seed 0): 292 kept, 91 533 frames (1.7 h at 15 Hz); the 8
others are fingertip grazes of 0.01..0.14 N (6) or failed inserts (2). Check of the format:
the kept episodes' own actions, replayed through the policy client (`pi05_mujoco.py
--replay`), put the tube in the hole 6 / 6.

**Policy server and client.** openpi runs on rbsn-ws in a container built from openpi's
`scripts/docker/serve_policy.Dockerfile` (image `openpi_server`, the clone at
`~/h2d/openpi`, weights in `~/h2d/openpi_cache`, port 8000 on the workstation's localhost,
reached through an SSH tunnel). JAX 0.5.3 runs on the RTX 5090 (driver 580); about 130 ms per
query through the tunnel.

    ssh rbsn-ws 'docker run -d --name pi05_server --gpus all -p 127.0.0.1:8000:8000 \
      -e OPENPI_DATA_HOME=/cache -e PYTHONPATH=/app/src:/app/packages/openpi-client/src \
      -v /root/h2d/openpi:/app -v /root/h2d/openpi_cache:/cache -w /app openpi_server \
      /.venv/bin/python scripts/serve_policy.py policy:checkpoint --policy.config=pi05_droid \
      --policy.dir=/cache/openpi-assets/checkpoints/pi05_droid'
    ssh -N -L 8000:localhost:8000 rbsn-ws &
    uv run --extra pi --extra robotskills python isaac/pi05_mujoco.py isaac/build/eval --episodes 13 --seed 1000

Evaluation: 52 episodes, 4 clients of 13 with spec seeds 1000..1003 (not the
demonstrations'), 40 s each. Success: tube in the hole (labware.seated) and no other tube
touched.

| 52 episodes | pi05_droid zero-shot (2026-12-12) | LoRA v5, step 12000 (2026-12-14) | LoRA v5, step 16000 |
|---|---|---|---|
| Success | 0 / 52 | 0 / 52 | 0 / 52 |
| Tube in the hole | 0 / 52 | 1 / 52 | 0 / 52 |
| Tube lifted more than 2 cm | 3 / 52 (at most 4 cm) | 5 / 52 | 21 / 52 (median 15 cm) |
| No other tube touched | 24 / 52 | 10 / 52 | 11 / 52 |

Zero-shot, as expected: DROID's joints are a Franka's and its gripper is not a Dex5. Where
nothing is touched the hand mostly stays away from the rack.
Video of an earlier zero-shot run: `docs/media/pi05_zero_shot_mujoco.mp4`.

**LoRA fine-tuning** (`h2d_openpi.py`, in the same image, nothing installed on the host,
openpi's clone not modified: the config is registered at start). pi05_droid's model (action
horizon 15) with LoRA adapters on the PaliGemma 2B backbone and the 300M action expert, base
weights frozen, no EMA; norm stats of our state and actions (the H2-D's joint ranges are not
a Franka's), batch 32.

    D=~/h2d/isaac_work/isaac/openpi.sh   # docker run ... openpi_server python /work/isaac/h2d_openpi.py
    $D convert /work/demos && $D norm_stats
    $D train --exp-name lora_v1 --steps 10000
    DOCKER_ARGS="-p 127.0.0.1:8000:8000" $D serve --exp-name lora_v1 --step 9999

**The LoRA runs**, each changing what the previous one showed was wrong. All evaluated on the
52 episodes above; lifted: the tube more than 2 cm above where it started; nearest cap:
median of the closest the pinch point came to the target cap (measured from v4 on).

| run | what changed | data | best checkpoint so far | what it showed |
|---|---|---|---|---|
| v1 | LoRA of pi05_droid, joint velocity actions, horizon 15 | 292 demos, 91 533 frames | 0 lifted, every checkpoint to 9999 | the hand stops above the rack where the scripted controller pauses: a still scene, a still action |
| v2 | the controller's waits dropped from the dataset | 292 demos, 80 407 frames | 0 lifted at 2000 | still stops above the rack |
| v3 | pushed demonstrations (DART): off the path for a few frames, then the controller's correction | 267 demos | 0 lifted at 2000 | still stops above the rack; openpi advises position, not velocity, actions |
| v4 | joint position actions (delta to the state) from pi05_base, horizon 16, as openpi's DROID position fine-tune | 267 demos, 73 467 frames | 0 lifted at 4000, nearest cap 38 mm | the hand now goes down to the rack, but one or two tubes off: "row 3, column 7" is not something it can see |
| v5 | touch in the state; the target named by its cap colour, the hole by an orange frame | 512 demos, 140 609 frames | 19999: 26 lifted, nearest cap 6 mm; 16000: 21 lifted, released 39 mm from the hole; 12000: 1 in the hole (light contacts) | finds the right cap, and from 16000 grasps and carries it; lets it go 39 to 66 mm (median) from the hole, often tilted; 0 successes |
| v6 | v5, with demonstrations also pushed while the tube is in the hand | 521 demos kept (30 to hold out) | step 4000 at three learning rates: 0 lifted (5e-4), 6 (1e-4), 4 (2.5e-5); 1e-4 on to 20000: at 19999 20 lifted, 3 in the hole, 1 success of 52 | 5e-4 breaks the policy (the arm goes up to the head); 1e-4 and the default are not told apart by 52 episodes, the default has the lower held-out error |

**v5: touch and a coloured target** (`--actions tactile`, 20 000 steps). Joint position
actions from pi05_base (horizon 16, delta actions), as openpi's DROID position fine-tune. The
state carries the hand's touch as well: 12 values, a contact flag and the force / 10 N for the
palm and each finger (`rack_task.Scene.touch`, from MuJoCo's contacts), already in 0..1 and
normalized by a fixed identity range. The target is named by what the cameras see, not by
its row and column: its cap is red, blue, white or black, two other tubes get the other
colours, and an orange frame marks the destination hole ("take the tube with the black cap
and put it into the hole marked in orange"). Demonstrations: 600 with random pushes before
the grasp (`--push --colors`), 542 kept, the last 30 held out at conversion: 512 episodes,
140 609 frames. Training: 20 000 steps, a checkpoint every 2000.

Each checkpoint on the 52 episodes above, touch on, and with zeros sent instead of the touch
(off: does the policy use it?). Nearest cap: closest the pinch point came to the target cap.

| step | touch | success | in the hole | tube picked | no other tube touched | nearest cap, median | within 10 mm |
|---|---|---|---|---|---|---|---|
| 2000 | on / off | 0 / 0 | 0 / 0 | 1 / 0 | 12 / 14 | 34.5 / 38.0 mm | 8 / 6 |
| 4000 | on / off | 0 / 0 | 0 / 0 | 4 / 3 | 15 / 18 | 26.9 / 28.5 mm | 12 / 9 |
| 4000, again, filmed | on | 0 | 0 | 7 | 13 | 24.8 mm | 12 |
| 8000 | on / off | 0 / 0 | 0 / 0 | 0 / 0 | 23 / 22 | 30.8 / 27.7 mm | 6 / 6 |
| 10000 | on | 0 | 0 | 1 | 4 | 11.8 mm | 23 |
| 12000 | on / off | 0 / 0 | 1 / 0 | 5 / 2 | 10 / 9 | 14.5 / 12.7 mm | 13 / 21 |
| 16000 | on / off | 0 / 0 | 0 / 0 | 21 / 14 | 11 / 4 | 8.0 / 7.0 mm | 29 / 31 |
| 16000, 4 actions per chunk | on | 0 | 0 | 13 | 8 | 15.4 mm | 18 |
| 19999 | on / off | 0 / 0 | 0 / 0 | 26 / 26 | 12 / 9 | 6.1 / 5.1 mm | 34 / 39 |
| 19999, sparse rack | on | 0 | 0 | 4 | 17 | 31.8 mm | 6 |

The policy samples (flow matching noise), so a rerun of the same checkpoint differs (4000).
By 10000 the hand finds the right cap (horizontal median 8 mm) but closes on it without
holding it and knocks the tubes around; 12000 holds it more often. Video, 12000, the tube in
the hole, not a success only for two light contacts (0.12 N and 0.32 N) with neighbouring
tubes: `docs/media/pi05_lora_v5_12000_in_hole.mp4` (15 fps, real time).

At 16000 the grasp works: 17 of the 21 tubes lifted go up about 15 cm, as in the
demonstrations, and stay in the hand while carried. The placement does not: none in the
hole, released 39 mm from it (median of the 21), often tilted (median 17 deg). Video, the
closest, 6 mm from the hole but tilted 17 deg: `docs/media/pi05_lora_v5_16000_near_hole.mp4`.
With the touch zeroed the hand gets as close to the cap (7 mm) but lifts 14 tubes instead of
21 and touches the neighbours more (4 clean instead of 11): as at 12000, the policy uses the
touch, though on 52 episodes the difference is not yet significant.

Executing 4 of the 16 actions of a chunk instead of 8 before asking again (`OPEN_LOOP=4`,
step 16000) is worse: 13 lifted, released 92 mm from the hole (median), tilt 25 deg.

19999, the last checkpoint: 26 lifted, with and without the touch, and no better at the
hole. Of the 26, released 66 mm from it (median; 39 mm at 16000), tilt 20 deg, 7 within
20 mm (6 at 16000). The closest, 2.4 mm, lies on the rack (tilt 36 deg). Five episodes (3 with
the touch, 2 without) leave the tube upright (under 4 deg) 15 to 19 mm from the marked hole,
one pitch of the rack (18 x 19.2 mm): in the next hole or beside it, these results cannot
tell. From here on each episode also saves `hole_offset_mm`, `bottom_above_base_mm` and
`seated_cell`, and the summary counts `other_hole`.

Sparse rack (`SPARSE=1`: only the target and the two coloured distractors, the same 52
episodes): 4 lifted instead of 26, the hand 31.8 mm from the cap (median) instead of 6.1.
This does not say whether the crowd of tubes makes the task hard: the policy was trained on
the half-full rack only, and in a scene it has never seen it no longer finds the cap. A
fair test of an easier rack needs demonstrations recorded in it.

v6 (`--actions tactile_v6`) is v5 with demonstrations also pushed with the tube in hand
(`--push-late`: lift, hold, carry and alignment over the hole, none during the insertion):
600 recorded, 521 kept.

v6 starts with a learning-rate probe: the same data (491 demonstrations, 30 kept out) to step
4000 at three peak rates of openpi's cosine schedule, 5e-4 (Dexbotic's LoRA recipe for
pi0.5), 1e-4 and the default 2.5e-5 that v1 to v5 used (`h2d_openpi.py train --lr`). Three
kinds of evidence per arm, side by side in `python3 isaac/lr_probe.py`:

- training: the loss at 500 / 1000 / 2000 / 4000 and the largest gradient norm (stable? how fast?);
- held out: `holdout_error.py`, the error of the predicted actions on the 30 demonstrations the
  arm never saw, in mrad over the arm joints, next to that of a policy that holds still. One
  number per checkpoint with no rollout luck in it, but open loop;
- rollouts: the 52 evaluation episodes, with a video of the whole robot (`--overview`).

The arm that goes on to 20000 steps: the one with the most tubes lifted if it leads by 8 of
52 or more (less is not told apart: v5's step 4000 gave 4 and 7 on two runs); else the hand
closest to the cap if by more than 3 mm and also closer episode by episode (sign test on the
52 scenes the arms share, p < 0.05); else the lowest held-out error; else the lower rate.
An arm whose loss is not finite is out.

Step 4000, 52 episodes with the touch on, 30 held-out demonstrations (2026-12-15):

| | 5e-4 | 1e-4 | 2.5e-5 (default) |
|---|---|---|---|
| loss at 500 / 1000 / 2000 / 4000 | 0.0136 / 0.0311 / 0.0104 / 0.0083 | 0.0144 / 0.0093 / 0.0060 / 0.0038 | 0.0204 / 0.0111 / 0.0061 / 0.0035 |
| held out, arm error of the 8 actions run (holding still: 41.5 mrad) | 26.6 mrad | 19.0 mrad | 14.1 mrad |
| held out, last third of the episode | 17.9 mrad | 14.9 mrad | 6.8 mrad |
| lifted (over 10 cm) | 0 (0) | 6 (5) | 4 (3) |
| nearest cap, median | 115.4 and 98.4 mm (two evaluations) | 37.9 mm | 74.3 mm |
| within 10 mm of the cap | 0 | 8 | 4 |
| never within 80 mm of the cap | 43 and 40 | 14 | 23 |
| in the hole | 0 | 0 | 0 |

- 5e-4 is too high here. The loss jumps to 0.067 at step 950, where the rate reaches its peak,
  and ends at twice the other arms'. In about 40 of 52 episodes the arm ends at shoulder or head
  height, a motion no demonstration has; with 1e-4 that happens in one episode.
- 1e-4 and the default are not told apart by the rollouts. 1e-4 lifts 6 against 4 and its
  median distance to the cap is half, but it comes closer in 29 of the 51 scenes where the two
  differ (sign test p = 0.40), and the median of 52 such distances moves by itself: the same
  5e-4 checkpoint gave 115.4 and 98.4 mm.
- The held-out error does separate them, and it repeats (26.58 and 26.59 mrad on the two 5e-4
  evaluations): the default is at 14.1 mrad against 19.0, with the gap in the middle and last
  third of the episode (grasp, carry, insertion), not in the approach (17.1 against 17.0).
  It is an open-loop number: how much of it carries to the rollouts is not known.
- With the default rate v6 at 4000 comes less close to the cap than v5 did at 4000 (74 against
  26 mm; closer in 8 of 52 scenes), on a dataset of about the same size (147 322 against
  140 609 frames). One run each, and v5's own early checkpoints went up and down (4 and 7 lifted
  at 4000, none at 8000), so this is not yet a statement about the v6 demonstrations.

The episode-by-episode test was added to the rule after these numbers were in, when the second
5e-4 evaluation showed how much the median moves. As first written (3 mm on the median alone)
the rule chose 1e-4, and the chain resumed that arm at 17:00 on 15 Dec; with the test it is
the default, on the held-out error.

The 5e-4 arm was evaluated twice because the evaluation moved: first from the local PC through
the SSH tunnel, then on rbsn-ws itself (`ON_SERVER=1`, clients in the `h2d_client` image,
`client.Dockerfile`), where the 1e-4 and default arms were evaluated. Checked before using it:
the first frames of three demonstrations rendered there differ from the stored ones by one grey
level at most, and three demonstrations replayed there give the same numbers as locally.

### 1e-4 on to 20000

The 1e-4 arm was kept for the full run. That was a decision by hand, against the corrected
rule, on the rollouts at 4000, where 1e-4 lifted more and came closer to the cap. The default
arm stopped at its checkpoint 4000, so the two rates are not compared beyond that step.

Training paused once, at checkpoint 12000, for an evaluation (12 minutes), resumed from it and
ended at 06:09 on 16 Dec (loss 0.0016 at step 19950). Same 52 scenes as every evaluation
above; the v5 columns are the v5 run at the default rate, so they differ from v6 in both data
and learning rate.

| v6 at 1e-4, step | 4000 | 8000 | 12000 | 16000 | 19999 | v5, 16000 | v5, 19999 |
|---|---|---|---|---|---|---|---|
| held-out arm error, 8 actions run (mrad) | 18.95 | 11.46 | 9.21 | 8.94 | 7.65 | | |
| lifted (over 10 cm) | 6 (5) | 0 (0) | 14 (12) | 34 (29) | 20 (14) | 21 (17) | 26 (14) |
| nearest the hand comes to the cap, median (mm) | 37.9 | 35.4 | 20.5 | 5.9 | 9.9 | 7.1 | 5.9 |
| within 10 mm of the cap | 8 | 2 | 17 | 35 | 27 | 29 | 34 |
| no contact with another tube | 23 | 18 | 24 | 12 | 5 | 11 | 12 |
| lifted tubes that end within 20 mm of the hole | 1 | 0 | 3 | 7 | 5 | 6 | 6 |
| lifted tubes that end off the table | 2 | 0 | 2 | 5 | 9 | 1 | 4 |
| in the hole | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| success (in the hole, no other tube touched) | 0 | 0 | 0 | 0 | 1 | 0 | 0 |

- Step 19999 gives the first success of a trained policy on this task (`s2`, episode 12: 0.7 mm
  from the hole axis, tilt 0.6 degrees, no contact), and three tubes seated in their hole. The
  other two (`s1`, episodes 5 and 10; 0.8 and 2.4 mm) fail only on a contact with another tube.
- It is one success in 52: the rate is somewhere between about 0 and 10 %. Three in the hole
  against none for v5 at 19999 is not a significant difference by itself (Fisher p = 0.24), and
  v5 had one tube in its hole at 12000.
- The held-out error falls at every checkpoint, and the rollouts follow it only loosely: 16000
  lifts the most (34) and reaches the cap best, 19999 lifts fewer (20) but is the only one that
  seats a tube. As in v5, step 8000 lifts nothing between two checkpoints that do.
- Two things now cost most. Contacts: at 19999 only 5 episodes end without touching another
  tube (24 at 12000). And 9 of the 20 lifted tubes end off the table, against 5 of 34 at 16000.
- Against v5 at the same step v6 does not reach the cap better (16000: closer in 26 of 52
  scenes; 19999: in 21 of 52, p = 0.21). What differs is after the grasp: tubes that end within 5 mm of
  the hole are 3 of 20 lifted at 19999, against 1 of 26 for v5. Small counts.
- At 12000 two episodes came close without counting: a tube 2.7 mm from the axis of its hole
  with its bottom 20 mm above the rack base (`s1`, episode 2), and one seated upright in the
  hole next to its own (`s1`, episode 9).

### Step 19999 measured on 208 episodes

One success in 52 says little, so step 19999 ran on 156 more scenes (4 clients of 39, spec
seeds 3000 to 3003; `EPISODES=39 SEED=3000`). Seeds 2000 to 2003 stay unused, as the final test
set. With the 52 above:

| of 208 | episodes | share (95 % interval) |
|---|---|---|
| success (in the hole, no other tube touched) | 3 | 1.4 % (0.3 to 4.2) |
| in the hole | 7 | 3.4 % (1.4 to 6.8) |
| lifted | 92 | 44 % (37 to 51) |

Where the 208 episodes end:

- 116 never lift the tube. In 111 of them the hand comes within 30 mm of the cap, and in 107
  it touches another tube: it arrives, and does not close on the right tube.
- Of the 92 lifted, 26 end off the table, 7 in their hole, 8 seated in another hole (7 of them
  the hole next to the marked one, 18 to 28 mm away), 3 back in the cell they came from.
- The four tubes in their hole that do not count as successes are 0.8 to 2.4 mm from the axis;
  a finger or the tube touched a neighbour on the way.

Two changes at evaluation time, on the usual 52 scenes, both make it worse:

| step 19999, 52 scenes | as trained | sparse rack (`SPARSE=1`) | a new chunk every 4 actions (`OPEN_LOOP=4`) |
|---|---|---|---|
| lifted | 20 | 8 | 8 |
| in the hole | 3 | 1 | 0 |
| nearest the hand comes to the cap, median | 9.9 mm | 27.7 mm | 18.8 mm |
| closer to the cap than as trained, of 52 scenes | | 10 | 11 |

- The sparse rack does not tell how much the neighbours cost: the policy has only seen the
  full rack and reaches worse in an emptier one (v5 did the same: 4 lifted against 26).
- Asking for actions twice as often does not reduce the thrown tubes; it lifts fewer.

### v7 data: demonstrations from where the policy ends up

v6 at 19999 mostly fails next to the cap (116 of 208 episodes lift nothing, 111 of them with
the hand within 30 mm of it), in states no demonstration starts from: the pushed
demonstrations leave the controller's path by a random step, not the way the policy does. v7
keeps v6's data and adds two groups (`--actions tactile_v7`, dataset `h2d/rack_pinch_tac7`):

| group | how | recorded | kept | frames |
|---|---|---|---|---|
| v6's demonstrations | as above; the same 30 held out | 600 | 491 used | 147 322 |
| pushed on the way down to the cap | `record_pinch_demos.py --push --push-late --push-grasp --colors --seed 7`: also in the approach's last waypoints and the alignment, 0.02 to 0.05 rad/s | 300 | 236 | |
| takeovers | `dagger_demos.py`: LoRA v6 step 19999 drives for 4 to 30 s, then the scripted controller finishes; only its part is recorded (DAgger, one round) | 840 | 503 | |
| v7 | | | 1230 | 343 872 |

What the controller does at a takeover depends on what it finds (`dagger_demos.Takeover`):

| it finds | it does | takeovers | kept |
|---|---|---|---|
| the tube standing in a hole, not held | straight up as the hand is, opens there, approaches again | 493 | 421 |
| the tube held well (under 8 degrees of tilt, pinch within 12 mm of the cap) | up to the carrying height, then on | 85 | 60 |
| the same, the tube already at its hole | aligns and inserts | 15 | 11 |
| the tube held badly, still in a hole | lets it go, then as the first row | 20 | 9 |
| the open hand over the cap | on down | 3 | 2 |
| the tube fallen or off the rack (133), or held tilted in the air (72) | no demonstration | 205 | |
| the tube already in its hole | nothing to do | 19 | |

- A takeover is kept if the tube ends in its hole and nothing new is touched: contacts the hand
  was resting in when the controller took over do not count while it withdraws (53 of the 503),
  and the episode stops at the first other one. 90 of the 113 that were tried and not kept
  ended on a contact.
- In 338 of the 503 the policy had already touched another tube, in 81 it had lifted the target.
- Checked before recording: with a recorded demonstration driving instead of the policy, the
  controller finished 48 of 48 takeovers at set times; re-recording v6 episodes with the
  changed recorder gives the same states and actions.
- What this does not cover. 84 % of the kept takeovers are a new approach: the tubes thrown
  off the table while carried (26 of 92 lifted) get the 71 demonstrations that start with the
  tube held, and a tube held tilted in the air gets none (lifting from there failed 5 times of
  5 in a trial). The states are v6's: a policy trained on v7 will fail elsewhere.

On rbsn-ws: `isaac/collect_v7.sh` (12 clients of 70 episodes on one policy server, spec
seeds 5000 to 5011; 43 minutes), then `h2d_openpi.py convert /work/demos_v6
/work/demos_v7_grasp /work/dagger_v7/s0 ... --actions tactile_v7 --holdout 30` and `norm_stats`.

### Where the checkpoints are

The checkpoints of v4, v5 and v6 (13 steps, 123 GB) are on the lab NAS, in
`Alessandro/checkpoint`: one folder per version (`v4`, `v5`, `v6-lr2.5e-5`, `v6-lr1e-4`,
`v6-lr5e-4`), one folder per step inside. `VERSIONS.md` there says what each version is, its
results by step and how to load one again; `SHA256SUMS` lists the 457 files. Copied on 16 Dec
2026 and every file read back from the NAS against its checksum.

### The same task in Isaac Sim (sim2sim, 16 Dec 2026)

`rack_isaac.py` builds the episode of a spec in Isaac Sim 6.0.1: the same table, rack, tubes,
caps and orange hole frame (from the MuJoCo model of the spec, built in the same process and never
stepped), both 320x180 cameras, the 12 touch values (PhysX contact report on the hand's links) and
`DroidMotors`' absolute joint targets at 15 Hz (PhysX on the CPU at 600 Hz). After every control
period Isaac's state is copied into the MuJoCo model, so `pi05_mujoco.episode` (request, chunking,
metrics) runs unchanged and MuJoCo renders the same state next to Isaac's images.
`pi05_isaac.py` is the client (one Isaac process per episode), `compare_sim2sim.py` makes the
tables and side-by-side images, `eval_isaac.sh` runs either on rbsn-ws:

    JOBS=3 isaac/eval_isaac.sh replay /work/demos_v6 --episodes 12 --videos 2 --overview
    JOBS=3 isaac/eval_isaac.sh policy lora_v6_lr1e-4 19999 --episodes 13 --seed 1000 --videos 3 --overview

Each Isaac process takes 11 to 17 GB of RAM and 1.3 GB of the GPU, and 3 to 4 minutes to start.
Eight at a time ran the 62 GB workstation out of memory (its OOM killer took desktop processes):
keep `JOBS` at 3 or 4; the client's container is capped at `MEMORY` (48 GB by default). The
policy server (`h2d_serve_isaac`, port 8001) takes 35 % of the GPU and 6.5 GB of RAM. With 3 jobs a
40 s episode takes about 7 minutes; 13 scenes 27 minutes.

**Images.** MuJoCo's colours are display values: in Isaac they are turned to linear, the tone map
is linear, no auto exposure; floor texture, sky and the three lights come from the MuJoCo model,
the light levels (`H2D_AMBIENT` 1.15, `H2D_LIGHT` 0.85) fitted on two renders. Same state, same
camera: geometry matches; the mean absolute difference is 14 grey levels of 255 on the scene
camera (1573 policy frames, 90th percentile 15) and 18 on the wrist camera (90th percentile 20).
What is left: Isaac's shadows are soft and lighter, the table a little more orange, the hand's
shading different, MuJoCo's checker floor aliased. Same layout, colours within a few per cent.

**Replay of the scripted demonstrations, open loop** (`position_actions` of `demos_v6`, the first
kept demonstrations of the file):

| | MuJoCo | Isaac, torsion patch 0.25 x spec | Isaac, torsion patch 5 mm |
|---|---|---|---|
| demonstrations | 12 | 6 | 12 |
| tube lifted | 12 | 6 | 11 |
| tube in the hole | 10 | 0 | 0 |
| no other tube touched | 11 | 0 | 5 |

The arm follows the same targets within 9 mrad (median; up to 65 mrad in the first second), the
pinch closes on the same frame (thumb and index in contact on 216 frames of ~310 in both), the
pinch force Isaac reports is 1.3 to 1.7 times MuJoCo's in 5 of 6 demonstrations (equal in one).
Lifted and carried, the tube hangs 3 to 6 degrees from vertical and 4 to 7 mm off its MuJoCo path
(1 to 2 degrees in MuJoCo); over the hole it stops on the rack's top grid, 42 mm above the base
(the top bars), where MuJoCo's slides down through 0.5 mm of clearance a side (14 mm hole, 13 mm
tube). When the hand opens it falls over or off the table. The scripted demonstrations work only
within MuJoCo's soft contacts; PhysX's rigid ones, with the same friction, do not let the tube in.

**pi0.5 LoRA `lora_v6_lr1e-4` step 19999, 13 scenes of seed 1000**, Isaac physics and Isaac images,
against `build/eval_lora_v6_lr1e-4_19999/s0`:

| scene | MuJoCo | Isaac |
|---|---|---|
| 0: black (2, 5) to (1, 1) | not lifted, cap 18 mm, 11 contacts | not lifted, cap 30 mm, 10 contacts |
| 1: blue (3, 8) to (3, 3) | not lifted, cap 4 mm, 1 contact | not lifted, cap 73 mm, 0 contacts |
| 2: white (1, 6) to (4, 9) | not lifted, cap 12 mm, 6 contacts | not lifted, cap 31 mm, 3 contacts |
| 3: black (2, 1) to (1, 7) | not lifted, cap 4 mm, 4 contacts | lifted 14 cm, dropped 257 mm from the hole, 1 contact |
| 4: blue (3, 4) to (2, 0) | not lifted, cap 28 mm, 8 contacts | not lifted, cap 36 mm, 9 contacts |
| 5: black (3, 9) to (4, 1) | not lifted, cap 5 mm, 0 contacts | not lifted, cap 23 mm, 3 contacts |
| 6: red (4, 9) to (3, 0) | not lifted, cap 2 mm, 1 contact | not lifted, cap 36 mm, 0 contacts |
| 7: black (1, 6) to (0, 0) | lifted 15 cm, off the table, 5 contacts | not lifted, cap 20 mm, 2 contacts |
| 8: white (4, 8) to (0, 2) | not lifted, cap 4 mm, 2 contacts | not lifted, cap 32 mm, 5 contacts |
| 9: red (0, 0) to (2, 4) | lifted 6 cm, off the table, 4 contacts | not lifted, cap 19 mm, 2 contacts |
| 10: red (1, 0) to (1, 3) | not lifted, cap 9 mm, 4 contacts | not lifted, cap 2 mm, 0 contacts |
| 11: red (1, 5) to (2, 0) | lifted 14 cm, off the table, 1 contact | not lifted, cap 23 mm, 1 contact |
| 12: black (3, 7) to (2, 3) | not lifted, cap 26 mm, 4 contacts | not lifted, cap 5 mm, 5 contacts |
| success / in the hole | 0 / 0 | 0 / 0 |
| lifted | 3 / 13 | 1 / 13 |
| no other tube touched | 1 / 13 | 3 / 13 |
| nearest cap, median | 7.5 mm | 23 mm |
| within 10 mm of the cap | 8 / 13 | 3 / 13 |

Neither simulator puts a tube in its hole on these 13 scenes. In Isaac the hand gets less close to
the cap (median 23 mm against 7.5) and lifts one tube instead of three, and not on the same
scenes: 13 scenes are too few to tell this from chance, the closed loop diverges from the first
chunk on. The policy is not worse on everything in Isaac: it touches fewer other tubes.

The same 13 scenes on Isaac's physics with MuJoCo's images of Isaac's state (`--images mujoco`)
separate the two: the hand gets as close to the cap as in MuJoCo, and the lifts stay rare.

| | MuJoCo | Isaac, Isaac images | Isaac, MuJoCo images |
|---|---|---|---|
| in the hole | 0 / 13 | 0 / 13 | 0 / 13 |
| lifted | 3 / 13 | 1 / 13 | 1 / 13 (scene 0, dropped 201 mm from the hole) |
| no other tube touched | 1 / 13 | 3 / 13 | 2 / 13 |
| nearest cap, median | 7.5 mm | 23 mm | 8.6 mm |
| within 10 mm of the cap | 8 / 13 | 3 / 13 | 7 / 13 |

With MuJoCo's images the hand ends nearer the cap than with Isaac's on 10 of the 13 scenes. So
the approach is lost to the images: a difference of 14 grey levels of 255, mostly shadows, that
openpi's colour augmentation (brightness, contrast, saturation; crop and rotation on the scene
camera) does not cover. What is left, one lift instead of three, is physics, as in the replays.

What differs between the two simulators, and how much:

- contact: MuJoCo's soft (penetrating, `solref`) against PhysX's rigid; this alone stops every
  replayed demonstration on the rack's top grid. Not randomised in training: `sample_spec` draws
  friction, torsional friction, the hand's gain, the rack's place and the cameras', not contact
  softness, masses or damping;
- torsional friction: MuJoCo's coefficient against a PhysX patch radius, mapped by a chosen ratio
  (0.25 x, i.e. 0.3 to 1.3 mm) or one radius (5 mm); neither lets a tube in;
- touch: Isaac's is the mean impulse over the 20 steps of a period, MuJoCo's the force of the
  last step; same frames in contact, Isaac's pinch force 1.3 to 1.7 times higher;
- images: 14 (scene) and 18 (wrist) grey levels of 255, from soft shadows and shading;
- robot: Isaac's base is fixed, torques are not clipped as in MuJoCo.

Checked: scene, cameras (pose, field of view, clip planes), lights, the first frame after reset,
replay of 12 demonstrations with two torsion settings, the policy on 13 scenes with Isaac's images
and with MuJoCo's. Not checked: more than 13 scenes, PhysX's solver iterations and contact offsets
and the joints' damping and friction after the URDF import (all left at their defaults), a
one-frame render lag while moving.

#### v7r: v7 with domain randomization

What the comparison found, put into the data: `domain_rand.py` draws per episode the stiffness
of the hand / cap and of the tube / rack contacts (`solref` time constant down to 4 ms from
MuJoCo's 20 ms, `solimp`), the tube's mass (x 0.8 to 1.2), the arm's damping, friction loss and
armature (x 0.7 to 1.3), a command latency of 0 to 2 control periods, and the direction (turned up
to 60 deg, tilted up to 15 deg), strength and shadows of the three lights and the headlight.
`--rand` in `record_pinch_demos.py` and `dagger_demos.py` turns it on, the spec keeps the draw
under `"rand"`. The variant `tactile_v7r` of `h2d_openpi.py` trains on it, with noise on the
training samples' state (0.01 rad) and touch (0.02 on the forces, 2 % of the flags flipped), not
on served observations. `collect_v7r.sh` records and converts it all, every episode randomized (no training); the
evaluation scenes stay nominal, `--rand` is off by default. The ranges of
mass, damping, latency and noise are estimates, not measured on the H2-D.

The scripted controller keeps fewer episodes: 33 of 40 without, 20 of 40 with (seed 7, the v7
grasp recipe, locally). Reset to nominal one group at a time: tube / rack contacts 29, latency 25,
mass and damping 24, the hand's contacts 17. The stiff rack fails it the way Isaac does, but the
kept share is about even over its range (5 of 12 stiffest, 8 of 15 softest), so the data covers
it; `collect_v7r.sh` records twice v7's scripted episodes for that. On rbsn-ws, same seeds without
and with `--rand`: scripted (seed 17) 17 and 13 kept of 24, takeovers of the v6 policy (seeds
6000-6003, 6 each) 12 and 12 of 24. Not checked yet: that v7r's
data makes a policy that does better, in MuJoCo or in Isaac.

## Lab rack and BD Vacutainer tubes

`src/h2d_skill/sim/labware.py` describes the tubes and the rack once, with primitives, for both
simulators. BD publishes no CAD for its tubes, and the ready-made lab assets we found are either
non-commercial (LabUtopia, CC BY-NC 4.0) or have no licence (AutoBio). So the geometry is ours,
built from nominal dimensions:

- tubes 13x75 (K2EDTA, 4 mL, lavender), 13x100 (SST, 5 mL, gold), 16x100 (serum, 10 mL, red),
  from the BD Vacutainer tube guide; PET body, blood column (1.0506 g/mL, Trudnowski & Rico 1974);
- rack: Sarstedt 93.853 block rack D13, 50 places (5 x 10), 180 x 96 x 45 mm, polypropylene.

Values marked MEASURE in the code are not published (cap size, wall thickness, hole pitch and
size, friction) and should come from a caliper on real tubes and racks.

Each tube holds a random volume of blood, uniform between 20 % and 100 % of its draw volume
(`rack_with_tubes(..., seed=7)`, reproducible). The liquid has its own mass, so mass and centre
of mass follow the fill: with less liquid the centre of mass rises toward the cap. Four loose
tubes stand beside the rack, because the 45 mm rack hides the liquid level of the tubes in it.

`export_lab.py` writes the scene for Isaac; `lab_scene.py` builds it, lets the tubes settle for
2 s and renders it, both with RTX real time and path traced. 21 tubes after 2 s: max tilt
0.23 deg in MuJoCo, 0.0 in Isaac.

Materials in Isaac: the PET body uses NVIDIA's OmniGlass MDL (IOR 1.575) as a thin-walled
surface. The 0.8 mm wall barely bends light, and a thin-walled shell avoids nesting the liquid in
a second refracting volume, which RTX does not handle well. The blood is an opaque dark red,
glossy surface.

![Rack and tubes in Isaac Sim](../docs/media/lab_rack_isaac.png)
