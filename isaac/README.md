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
2. **Gravity off on the arm and body links**, as `gravcomp` does in MuJoCo and as Unitree's own
   Isaac configuration of the H2-D does: it stands in for the arm controller's gravity
   feed-forward.
3. **Armature 0.01 on every joint**, the generic unitree_mujoco value the MuJoCo model uses.
   Without it the 4 g finger links made PhysX diverge as soon as the fingers moved.

## Checked (2026-12-12)

| | Isaac Sim 6.0.1 | MuJoCo 4.0.1 |
|---|---|---|
| Joints | 60 | 60 |
| Holding the home pose 2 s, worst joint | 0.024 rad (left wrist pitch) | |
| Closing both hands 2 s, worst driven joint | 0.028 rad | 0.031 rad |
| Coupled joints vs leader x ratio | 0.000 rad | 0.000 rad |
| Speed, one robot, 600 Hz | about 0.1 x real time (CPU pipeline) | about 25 x real time |

## Tactile sensors

The 94 sensors per hand are the same boxes in both simulators (exported from `sim/dex5.py`):
centre, orientation and size on the surface of their link. In MuJoCo each box is a touch
sensor. In Isaac, a contact sensor counts the contacts within a sphere around its centre,
which on a grid of boxes either leaves gaps or counts a contact twice: a first version with
one sphere per sensor saw the palm only, while the fingers were touching between the spheres.
So each sensing link (palm, and tip, pad and root of the fingers) gets one contact sensor that
reports all its contacts, and each contact's normal force goes to the box it falls in.

Check: the right hand closes for 2 s around a fixed cylinder of the can's size, centred on its
grasp point.

| | Isaac Sim 6.0.1 | MuJoCo 4.0.1 |
|---|---|---|
| Regions in contact | palm, index, middle, ring and little tips | palm, index, middle, ring and little tips |
| Palm | 12.5 N | 29.9 N |
| Index / middle / ring / little tip | 3.2 / 4.6 / 4.1 / 4.9 N | 6.5 / 4.8 / 6.8 / 19.0 N |
| Total | 29.1 N | 67.0 N |

Same regions, but MuJoCo reads about twice the force. The two contact models differ (PhysX
rigid contacts against MuJoCo's soft ones), and a finger at its 0.93 Nm torque limit can push
with roughly 10 to 20 N at the tip, so MuJoCo's 19 N on the little finger is at the edge of
what the motors allow. Which one is closer to the real Dex5-1P needs a measurement on the hand.

Not done yet: objects and scenes, cameras, and a comparison of whole trajectories between the
two simulators.

## Same grasp in both simulators

`record_reference.py` runs a scripted right-hand pick of the can in MuJoCo and records the
joint targets every 1/30 s. `replay.py` sends the same targets to the robot in Isaac Sim
(600 Hz physics) and renders the run with RTX from the same camera.

| Check (2026-12-12) | MuJoCo | Isaac Sim |
|---|---|---|
| Can lifted | 9.7 cm | 9.3 cm |
| Can upright at the end (axis z) | 0.998 | 0.997 |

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
