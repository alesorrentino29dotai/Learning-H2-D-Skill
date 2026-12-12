# Control architecture: closed-loop grasp and place

Prototype, simulation only. This page describes how the H2-D arm and Dex5 hand are driven
for lab manipulation (pick a blood-collection tube, put it into another hole of a D13 rack),
as the code is on 2026-12-12. It is written from the code; where the code marks a value
ASSUMED or MEASURE, so does this page. Nothing here has been checked on the real robot.

Files:

| Layer | File |
|---|---|
| Task / phase state machine, arm reference, hand closure | `src/h2d_skill/sim/grasp_control.py` (`GraspController`) |
| Robot model for IK and gravity feed-forward | `src/h2d_skill/sim/kinematics.py` (`UrdfModel`, numpy only) |
| Robot data handed to the controller | `src/h2d_skill/sim/model.py` (`lowcmd_config`, `_ARM_GAINS`) |
| Hand postures, grasp points, Dex5 gains and limits | `src/h2d_skill/sim/dex5.py` |
| MuJoCo back-end | `src/h2d_skill/sim/lowcmd_mujoco.py` (`MujocoRobot`), `isaac/grasp_mujoco.py` (runner) |
| Isaac Sim back-end | `isaac/grasp_isaac.py` (runner and back-end in one script) |

`grasp_control.py` and `kinematics.py` import nothing but numpy, so the same files run in the
repo's Python (MuJoCo) and in Isaac Sim's Python (`grasp_isaac.py` puts `src/h2d_skill/sim` on
`sys.path`).

## Layers

```mermaid
flowchart TB
    subgraph task["Task layer (grasp_control.GraspController.step, 30 Hz)"]
        SM["Phase state machine<br/>approach, align, close, lift, hold,<br/>carry, align_hole, insert, release, retreat,<br/>reopen, done, failed"]
        REF["Cartesian reference of the grasp point<br/>ref + integral correction, orientation rot"]
        CLO["Closure per finger 0..1<br/>(stops at first touch + squeeze)"]
        SM --> REF
        SM --> CLO
    end
    subgraph model["Robot model (kinematics.UrdfModel, from the URDF)"]
        IK["Damped least-squares IK<br/>7 arm joints, 10 iterations"]
        GRAV["Gravity feed-forward<br/>both arms + driven hand joints"]
    end
    subgraph low["Low-level command (one MotorCmd per motor)"]
        ARM["Active arm: q = IK, kp/kd 140/3, wrist 50/2, tau = gravity"]
        OTHER["Other arm: q = held start pose, same gains, tau = gravity"]
        HAND["16 driven Dex5 joints: q = open + c (closed - open),<br/>kp/kd 1.5/0.1, tau = gravity"]
    end
    REF --> IK --> ARM
    GRAV --> ARM
    GRAV --> OTHER
    GRAV --> HAND
    CLO --> HAND
    ARM --> MOTOR["Motor (in the simulator):<br/>tau + kp (q - q_meas) + kd (dq - dq_meas),<br/>within the torque limit"]
    OTHER --> MOTOR
    HAND --> MOTOR
```

### 1. Task layer: the phase state machine

`GraspController.step(obs)` is called once per control period. It runs the handler of the
current phase (`_approach`, `_align`, ...), which moves the Cartesian reference `ref` of the
grasp point (and, for the pinch and for keeping a tube upright, the orientation reference
`rot`) and the closure of each finger. Then it turns the reference into motor commands.

```mermaid
stateDiagram-v2
    [*] --> approach: start (reference = measured grasp point)
    approach --> align: last waypoint reached
    approach --> close: touch > TOUCH_N at the last waypoint
    align --> close: error < ALIGN_TOL, or ALIGN_TIMEOUT, or touch
    close --> lift: grasp held (see below)
    close --> reopen: not held, attempt < MAX_ATTEMPTS
    close --> failed: not held, last attempt
    reopen --> approach: hand open (waypoint 1: above and beside the object)
    lift --> hold: lifted by `lift`
    lift --> reopen: object DROP behind the hand
    lift --> failed: dropped, last attempt
    hold --> done: HOLD_TIME, no `place`
    hold --> carry: HOLD_TIME, with `place`
    hold --> reopen: dropped
    carry --> align_hole: over the hole, CLEAR above the top plate
    align_hole --> insert: within HOLE_TOL and TILT_TOL for 3 periods, or ALIGN_TIMEOUT
    insert --> release: tube bottom below release_z
    insert --> align_hole: stuck (hand down STUCK more than the tube): back up BACK_UP
    insert --> failed: stuck after MAX_INSERTS
    release --> retreat: fingers open + 0.3 s
    retreat --> done: back RETREAT along the approach, then up 8 cm
    done --> [*]
    failed --> [*]
```

Phases and what each one closes the loop on (all on measured values):

| Phase | Reference moves | Feedback used | Exit |
|---|---|---|---|
| `approach` | 4 waypoints: a fixed point (0.28, -0.20, 1.12) m, above-beside the grasp point, beside it, the grasp point; 0.25 m/s, last two 0.08 m/s. With `hand_rot` the hand turns at 60 deg/s first and does not go past waypoint 2 before it has turned | object pose every period (waypoints follow it); touch on the last segment | `align`, or `close` on touch |
| `align` | toward the grasp point, plus an integral correction `0.3 x error`, clipped to ±1 cm | measured grasp point (FK of measured q) vs reference | error < 3 mm or 1.5 s, or touch |
| `close` | fingers close at 1/0.8 s; with `in_hole` (wrap grasp) the hand follows the tube so it stays where it stood (gain 0.3) | tactile force per finger | all fingers settled + 0.2 s |
| `lift` | up to `lift` above the grasp height (0.10 m; 0.13 m in the rack scene), 0.08 m/s; first 5 cm at 0.03 m/s when `in_hole` | object height vs hand height (`DROP`); with `in_hole` and the wrap grasp also tube position and tilt | `hold` |
| `hold` | still for 1 s | `DROP` check | `carry` or `done` |
| `carry` | over the hole at carrying height, then down to 8 mm above the top plate | measured hand-to-tube-bottom offset | `align_hole` |
| `align_hole` | xy integral on tube bottom vs hole centre (gain 0.3, a third of it for the pinch); hand rotation that brings the tube axis vertical (gain 0.3) | tube bottom position, tube axis | 0.3 mm and 0.5 deg for 3 periods, or 1.5 s |
| `insert` | down at 15 mm/s, still correcting at half gain | hand descent vs tube descent (`STUCK` 4 mm) | `release` below `release_z`; back to `align_hole` if stuck |
| `release` | fingers open at 1/0.8 s | – | open + 0.3 s |
| `retreat` | 6 cm back along the approach direction, then 8 cm up | – | `done` |
| `reopen` | fingers open | – | `approach` from waypoint 1, correction reset |

The grasp is held when:
- default (`tube`, `power`): at least two of index..little touched, and the thumb touched or
  the palm reads more than `TOUCH_N`;
- with `grip` in the config (`pinch`: `[1, 2]`): every listed finger touched (thumb and index).

Constants (top of `grasp_control.py`): `TOUCH_N` 0.2 N, `GRIP_TORQUE` 0.4 Nm, `CLOSE_TIME`
0.8 s, `ALIGN_TOL` 3 mm, `HOLE_TOL` 0.3 mm, `TILT_TOL` 0.5 deg, `INSERT_SPEED` 15 mm/s,
`STUCK` 4 mm, `MAX_ATTEMPTS` 2, `MAX_INSERTS` 4, `DROP` 2 cm.

### 2. Arm: IK and gravity feed-forward

The controller does not ask the simulator for kinematics or dynamics: `kinematics.UrdfModel`
reads the URDF (`isaac/build/h2d_dex5/h2d_dex5.urdf`, written by `isaac/export_urdf.py`) and
gives forward kinematics, the 6 x n Jacobian of a point on a link, and gravity torques. Mimic
joints (the coupled distal finger joints) are filled in from their leader, and their gravity
share goes to the leader. World frame = the URDF root (the base sits at the origin in both
simulators). `isaac/README.md` reports the model matches MuJoCo's link poses, Jacobian and
gravity torques to 1e-6 (`tests/test_grasp_control.py`).

Per control period:

1. `target = ref + correction` (Cartesian, world frame).
2. IK (`GraspController.ik`): damped least squares (damping 0.03) on position and orientation
   (`rot`) of the grasp point, 7 joints of the active arm, 10 iterations, starting from the
   measured joints with the arm replaced by the last commanded arm joints; null-space pull
   toward 0 (gain 0.05); clipped to the URDF joint limits.
3. `tau = UrdfModel.gravity(q_measured, arm + other_arm + hand)`: the torques that hold the
   robot still against gravity, at the measured configuration. The held object's weight is
   not compensated.

The grasp point is `site_point` on `site_link` (the hand base): `dex5.TUBE_GRASP_POINT` for
`tube`, `dex5.GRASP_POINT` for `power`, `dex5.PINCH_POINT` for `pinch`. Orientation reference:
the start orientation, or `hand_rot` for the pinch (palm down, fingers toward +x), then
turned by the tilt corrections.

### 3. Low-level command: `MotorCmd`

```python
@dataclass
class MotorCmd:
    q: float          # position target
    dq: float = 0.0   # velocity target (always 0 here)
    kp: float = 0.0
    kd: float = 0.0
    tau: float = 0.0  # feed-forward torque
```

One per commanded motor, every 1/30 s, shaped like a Unitree `rt/lowcmd` motor command; the
motor applies `tau + kp (q - q_meas) + kd (dq - dq_meas)` within its torque limit. The code
models this on unitree_sim_isaaclab and xr_teleoperate (gravity feed-forward from the URDF, as
xr_teleoperate does with Pinocchio).

| Motors | kp | kd | Torque limit | Source |
|---|---|---|---|---|
| shoulder pitch/roll/yaw, elbow (both arms) | 140 | 3 | from the URDF | xr_teleoperate `H2_ArmController` (`model._ARM_GAINS`) |
| wrist roll/pitch/yaw (both arms) | 50 | 2 | from the URDF | same |
| 16 driven Dex5 joints | 1.5 | 0.1 | 0.93 Nm | `dex5.PD_GAINS`: **ASSUMED**, the Dex3 SDK example values; 0.93 Nm from the left-hand URDF (the right-hand URDF gives 0 for fingers 2-5) |

Not commanded by the controller: waist and head are held at `C.HELD_JOINTS` (waist 0, head
pitch 0.45 rad to look at the table), the 4 coupled distal finger joints follow their leaders
(no motor), the base is fixed.

### 4. Hand: closure with tactile thresholds

Each grasp type has an `open` and a `closed` posture (joint targets of the 16 driven joints).
Each finger `f` has a closure `c_f` in 0..1 and its joints get `q = open + c_f (closed - open)`.

In `close`, `c_f` grows by `CONTROL_DT / CLOSE_TIME` per period until:
- the finger's tactile force passes `TOUCH_N` = 0.2 N: the closure at that moment is stored and
  the finger closes a further `squeeze_f = GRIP_TORQUE / kp / (largest joint travel of the
  finger)`, so that it presses with about 0.4 Nm on its most-moving joint whatever the object's
  size (Dex5-1P sensor threshold for comparison: 10 g = 0.098 N);
- or it reaches 1 (closed posture) without touching: that finger missed.

The tactile force per finger (0 = palm) is the mean normal force between the hand's links and
the object over the control period; how each back-end measures it is below.

## Grasp types

From `model.lowcmd_config(side, grasp)` and `dex5.py`:

| Grasp | Postures | Grasp point (hand base frame) | Hold rule | Used by |
|---|---|---|---|---|
| `tube` | fingers wrap a 13 mm tube from the side: `TUBE_GRASP` (flex 1.5) | `TUBE_GRASP_POINT` (-0.030, 0.060, ±0.045), from a sweep in MuJoCo | 2 fingers + thumb or palm | `grasp_mujoco.py tube` |
| `power` | can-sized cylinder: `POWER_GRASP` (flex 1.1) | `GRASP_POINT` (-0.030, 0.060, ±0.030), from a sweep | 2 fingers + thumb or palm | `grasp_mujoco.py can` |
| `pinch` | thumb and index tips on the cap, from above, palm down; middle..little straight. Path `PINCH_FROM` -> `PINCH`, open at closure `PINCH_OPEN` 0.56 (22 mm between the tips) | `PINCH_POINT` (0.0234, 0.1123, 0.0468), between the tips 15.5 mm apart (Hemogard cap) | thumb and index must both touch (`grip`) | `grasp_mujoco.py rack` (current code) |

The pinch is new and being worked on (uncommitted at the time of writing). What changes in
the controller with it (`hand_rot` present, `from_above`):
- the hand turns to `hand_rot` on the way in, and comes from above (`approach` (0, 0, 0.08));
- the tube hangs from the pinch like a pendulum: gravity keeps it vertical, the hole
  alignment gain is a third (`hole_gain`), and tilt corrections ignore the component about
  `PINCH_AXIS` (thumb tip to index tip), about which the tube swings freely;
- no "follow the tube while closing" and no straightening during the first 5 cm of the lift
  (`in_hole` corrections apply to the wrap grasp only);
- defined for the right hand only; needs the 8 holes of `PINCH_FREE` around the tube free;
  the tube is let go 7 mm above the rack's base (`release_z` in `grasp_mujoco.build_rack`).

`isaac/README.md` still describes the rack task with the `tube` wrap grasp from the side; the
code now uses `pinch` for the `rack` scene.

## Data flow, per control period

```mermaid
flowchart LR
    subgraph sim["Simulator (MuJoCo or Isaac Sim), 600 Hz"]
        PHYS["Physics step x 20"]
        ACC["Touch accumulator<br/>hand link vs object, normal force"]
        PHYS --> ACC
    end
    subgraph obs["Observation (measured)"]
        Q["q: joint positions<br/>(both arms + 16 hand joints)"]
        POSE["object_pose: x y z qw qx qy qz<br/>(simulator pose, stands in for perception)"]
        TOUCH["touch: N per finger, 0 = palm<br/>mean over the period"]
    end
    subgraph ctrl["GraspController.step, 30 Hz"]
        PH["phase handler"]
        FK["FK of q -> measured grasp point"]
        IKB["IK -> arm q targets"]
        GR["gravity(q) -> tau"]
        CL["closure -> hand q targets"]
    end
    CMD["dict joint -> MotorCmd(q, dq=0, kp, kd, tau)"]
    PHYS --> Q
    PHYS --> POSE
    ACC --> TOUCH
    Q --> FK --> PH
    POSE --> PH
    TOUCH --> PH
    PH --> IKB
    PH --> CL
    Q --> GR
    IKB --> CMD
    GR --> CMD
    CL --> CMD
    CMD --> PHYS
    ctrl -.->|"log: phase, attempt, errors, touch, closure"| LOG["log.json"]
```

Measured vs commanded:

| | Measured (in `Observation`) | Commanded (in `MotorCmd`) |
|---|---|---|
| Joints | position `q` only; joint velocity is not passed to the controller (the motor's `kd` term uses the simulator's own velocity) | `q`, `kp`, `kd`, `tau`; `dq` always 0 |
| Object | full pose from the simulator (no camera, no estimator) | – |
| Touch | per finger and palm, N, mean over the 20 physics steps | – |
| Grasp point | computed by the controller's FK from measured `q` | the Cartesian reference is internal; only joint targets leave the controller |

## The two simulator back-ends

Both run the same `GraspController`, built from the same `config` dict, at the same rates:

| | MuJoCo | Isaac Sim 6.0.1 |
|---|---|---|
| Runner | `isaac/grasp_mujoco.py` | `isaac/grasp_isaac.py` |
| Back-end | `lowcmd_mujoco.MujocoRobot` (`observe`, `apply`, `step`) | inline in the script's loop |
| Physics | `M.TIMESTEP` = 1/600 s | `DT` = 1/600 s, CPU pipeline |
| Control | `C.FPS` = 30 Hz, `substeps = round(1 / (30 x 1/600))` = 20 | `SUBSTEPS` = 20 |
| Gravity on arms and hands | on: `body_gravcomp` set to 0 for every body under both shoulders | on: `disableGravity` set to False on the arm and hand links (the imported USD has it off) |
| kp / kd | written into the position actuator (`gainprm[0]`, `biasprm[1..2]`) only when they change | `set_dof_gains` (SI) only when they change; other joints keep their imported gains |
| q | `d.ctrl` of the position actuator | `set_dof_position_targets` |
| tau | `d.qfrc_applied` on the joint's dof, clipped to the joint's actuator force range | `set_dof_efforts` before **every** physics step (efforts do not persist across steps) |
| Torque limit | actuator `forcerange` = joint `actfrcrange` (Dex5: ±0.93 Nm) | the imported drives' limits; the script does not clip `tau` |
| q measured | `d.qpos` | `get_dof_positions` |
| Object pose | free joint `qpos` | `RigidPrim.get_world_poses` |
| Touch | `mj_contactForce` of every contact between a hand body and the object, summed over the substeps, divided by their number | PhysX contact report (`subscribe_contact_report_events`) on the hand links and the object: \|impulse · normal\| summed over the period, divided by the period (20 x DT) |
| Extra outputs | `collisions` with the other tubes (`others`), `mujoco.mp4` | `other_n` (object against anything but the hand), RTX `frames.npz` |

Why the PhysX contact report and not Isaac's contact sensor, and why the mean over the period:
`isaac/README.md` ("Tactile sensors"): a single step's report is mostly zero impulses with
spikes while the hand moves, and the experimental contact sensor reported zero impulses.

Note on the MuJoCo model: `model.build_spec(hands="dex5")` sets `gravcomp = 1` on the hand
bodies, and `isaac/import_usd.py` turns gravity off on every link (fix 2 in `isaac/README.md`):
that is the default for everything else in the repo. The closed-loop runners switch gravity
back on for the arms and hands and let the feed-forward carry it.

## Configuration path

```mermaid
flowchart LR
    URDF["isaac/export_urdf.py<br/>-> build/h2d_dex5/h2d_dex5.urdf"]
    LC["model.lowcmd_config(side, grasp)<br/>joints, gains, postures, grasp point,<br/>hand_rot / grip / pinch_axis, held"]
    D5["dex5.py<br/>PD_GAINS, TORQUE_LIMIT, postures,<br/>GRASP_POINT, TUBE_GRASP_POINT, PINCH_*"]
    MG["model._ARM_GAINS"]
    GM["grasp_mujoco.run(kind)<br/>scene + config"]
    SJ["scene.json<br/>{scene, config}"]
    GI["grasp_isaac.py<br/>rebuilds the scene in USD"]
    GC1["GraspController (MuJoCo)"]
    GC2["GraspController (Isaac)"]
    D5 --> LC
    MG --> LC
    LC --> GM --> GC1
    GM --> SJ --> GI --> GC2
    URDF --> GC1
    URDF --> GC2
```

- `lowcmd_config` returns plain data (lists and dicts), because Isaac Sim reads it from JSON:
  it cannot import `model.py` (MuJoCo).
- `grasp_mujoco.main` writes `scene.json` = `{"scene": ..., "config": ...}`: table, floor,
  camera, objects (`labware.as_dict`), target body, grasp offset, `place` (hole centre,
  `top_z`, `release_z`), rack base height, object start pose. `grasp_isaac.py` builds the
  same scene and the same controller from it; optional `dx dy` moves the object without
  telling the controller.
- In the `rack` scene `grasp_isaac.py` passes `place` and `in_hole` but not the rack's
  `approach` and `lift`, which `grasp_mujoco.py` passes from its `RACK` dict; the Isaac run
  then uses the controller's defaults for those two.

Workflow (from `isaac/README.md`): run `grasp_mujoco.py` locally, rsync `isaac/` to the
workstation, run `grasp_isaac.py` in the `nvcr.io/nvidia/isaac-sim:6.0.1` container.

## ASSUMED and MEASURE values that affect control

| Value | Where | Status |
|---|---|---|
| Dex5 kp 1.5, kd 0.1 | `dex5.PD_GAINS` | ASSUMED (Dex3 SDK example) |
| Distal finger coupling ratio | `dex5.py` | ASSUMED |
| Dex5 joint damping, armature, friction | `dex5.py` | ASSUMED |
| Dex5 mount on the H2-D wrist | `dex5.WRIST_OFFSET` | ASSUMED |
| Tactile sensor placement and mapping onto the SDK message | `dex5.py` | ASSUMED |
| Rack hole size (14 mm), pitch, friction (0.4), tube cap and wall | `labware.py` | MEASURE |
| Grasp points | `dex5.py` | from sweeps in MuJoCo; Isaac's fingers hold a tube about 6 mm further from the palm (`isaac/README.md`) |
| Arm gains 140/3, 50/2 | `model._ARM_GAINS` | from xr_teleoperate, not checked on the robot |

## Mapping to the real robot

What the code says, and no more:
- `MotorCmd` has the fields of a Unitree `rt/lowcmd` motor command, and the controller is
  modelled on how unitree_sim_isaaclab and xr_teleoperate drive the H2-D: per-motor PD
  around a position target plus a gravity feed-forward torque from the URDF.
- There is no DDS / unitree_sdk2 code in this repo: no `rt/lowcmd` publisher and no
  `rt/lowstate` subscriber. On the robot, `Observation.q` would come from the motor state,
  `touch` from the Dex5-1P pressure sensors (mapping ASSUMED), and `object_pose` from
  perception, which does not exist yet (the simulator pose stands in for it).
- Separately, the policy interface (`deploy/contract.py`, 30 Hz joint-position state and
  action, see `docs/architecture.md`) is one level above this: a policy sends joint targets,
  this controller is the scripted closed-loop alternative that produces them.

## Open points (from `isaac/README.md` and the code)

- Isaac Sim: the tube does not come out of its rack hole yet with the wrap grasp; the pinch
  from above is the current attempt.
- Different finger loading between the simulators (Isaac the root joint, MuJoCo the middle
  one) and different tactile totals; which is closer to the real Dex5-1P needs a measurement.
- The held object's weight is not in the feed-forward.
- Joint velocity is not observed; `dq` is always 0.
