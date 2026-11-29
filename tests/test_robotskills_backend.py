"""The simulation side of the unitree_robotskills integration; Unitree's code is not needed here."""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations" / "unitree_robotskills"))

from sim_backend import SimBackend, SimCamera, SimRobot  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    backend = SimBackend(seed=4)
    robot = SimRobot(backend, SimpleNamespace(model="g1d", rate_hz=20.0))
    robot.start_publisher()
    assert backend.wait_ready(60), backend.error
    yield robot
    robot.stop_publisher()


def test_camera_serves_fresh_jpeg_frames(robot):
    camera = SimCamera(robot.backend)
    assert camera.connected
    snapshot = camera.snapshot()
    assert snapshot["fresh"] and snapshot["raw"][:2] == b"\xff\xd8"  # JPEG start marker


def test_commands_move_the_base_and_time_out(robot):
    scans = []
    robot.backend.scan_sink = lambda angle_min, increment, ranges: scans.append((angle_min, increment, len(ranges)))
    start = np.array(robot.backend.state()["pose"])
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        robot.send_command(vx=0.4, ang_z=0.0)
        time.sleep(0.05)
    moved = np.linalg.norm(np.array(robot.backend.state()["pose"])[:2] - start[:2])
    assert moved > 0.3
    assert robot.odom["position"][0] == pytest.approx(moved, abs=0.05)  # forward in the starting frame
    time.sleep(2.0)  # no commands: the watchdog stops the base
    assert abs(robot.backend.state()["velocity"][0]) < 0.02
    assert scans and scans[-1][2] == 1081
