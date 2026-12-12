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
| `diagnose.py` | Steps the robot and reports where the state first becomes non-finite | Isaac Sim |

## Running it

```bash
uv run python isaac/export_urdf.py isaac/build/h2d_dex5        # writes the URDF + meshes
uv run python isaac/hand_postures.py isaac/build/hand_postures.json  # hand targets for the check
rsync -az isaac/ rbsn-ws:h2d/isaac_work/isaac/
ssh rbsn-ws
cd ~/h2d/isaac_work && mkdir -p usd && chmod 777 usd           # the container does not run as root
R="docker run --rm --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network none \
   -v $PWD:/work --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1"
$R /work/isaac/import_usd.py /work/isaac/build/h2d_dex5/h2d_dex5.urdf /work/usd
$R /work/isaac/check_robot.py /work/usd/h2d_dex5/h2d_dex5.usda /work/isaac/build/hand_postures.json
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

Not done yet: contact and tactile sensors in Isaac, objects and scenes, cameras, and a
comparison of whole trajectories between the two simulators.
