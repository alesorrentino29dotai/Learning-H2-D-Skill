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

The tube grasp does not transfer to Isaac yet. Along the way: the arm reaches the same grasp
point in both simulators (within 2 mm), and one Isaac run (hands with convex decomposition,
before the sleep fix) lifted it 10.2 cm with 27 degrees of tilt, so the result flips with small
changes. The finger force is not the cause: the joint torques and contact forces match (see
above). What is left to look at: where the fingers and the thumb touch a 13 mm tube in each
simulator, and the open-loop command (Isaac replays MuJoCo's joint targets and does not see
where the tube actually is).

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
