"""v10's hole marker (isaac/hole_marker.py): the projection against MuJoCo's own cameras, the ring."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac"))
import hole_marker

XML = """<mujoco><visual><global fovy="45"/></visual><worldbody>
<light pos="0 0 3"/><geom name="ball" type="sphere" size="0.004" pos="0.42 -0.03 0.885" rgba="1 0 1 1"/>
<camera name="fixed" pos="0 0 2" fovy="34"/></worldbody></mujoco>"""
POINT = np.array([0.42, -0.03, 0.885])


def centroid(image: np.ndarray) -> np.ndarray:
    """Of the magenta ball's pixels, (u, v) with a pixel's centre half a pixel into it."""
    v, u = np.nonzero((image[..., 0] > 150) & (image[..., 1] < 80) & (image[..., 2] > 150))
    assert len(u) > 4
    return np.array([u.mean() + 0.5, v.mean() + 0.5])


def eye_forward(lookat, distance, azimuth, elevation):
    az, el = np.radians(azimuth), np.radians(elevation)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.array(lookat) - distance * forward, forward


def test_project_matches_mujoco():
    """A small ball where MuJoCo draws it: a free camera (the scene camera) and a model camera
    aimed as rack_task.Scene aims the rack's."""
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    try:
        renderer = mujoco.Renderer(m, 180, 320)
    except (RuntimeError, ImportError, mujoco.FatalError) as e:  # no OpenGL here
        pytest.skip(f"no renderer: {e!r}")
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.39, -0.06, 0.90], 0.5, 152.0, -54.0
    eye, forward = eye_forward(cam.lookat, cam.distance, cam.azimuth, cam.elevation)
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera=cam)
    assert np.abs(centroid(renderer.render()) - hole_marker.project(POINT, eye, forward, 45.0, 320, 180)).max() < 0.6
    renderer.close()

    f = np.array([0.40, -0.05, 0.86]) - eye
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(-f, x), -f]).flatten())
    m.cam_pos[0], m.cam_quat[0] = eye, quat
    mujoco.mj_forward(m, d)
    renderer = mujoco.Renderer(m, 224, 224)
    renderer.update_scene(d, camera="fixed")
    assert np.abs(centroid(renderer.render()) - hole_marker.project(POINT, eye, f, 34.0, 224, 224)).max() < 0.6
    renderer.close()


def test_draw_ring():
    image = np.zeros((180, 320, 3), np.uint8)
    out = hole_marker.draw(image, (100.5, 60.5), "scene")
    radius, thickness = hole_marker.RING["scene"]
    assert not image.any() and out.dtype == np.uint8
    v, u = np.nonzero(out.any(axis=2))
    r = np.hypot(u - 100, v - 60)
    assert (np.abs(r - radius) <= thickness / 2).all() and len(u) > 2 * np.pi * radius
    assert (out[v, u] == hole_marker.COLOR).all() and not out[60, 100].any()  # the hole itself stays as it is
    assert not hole_marker.draw(image, (-50.0, 400.0), "rack").any()  # off the image: nothing, no error


def test_project_pose_matches_mujoco_for_a_camera_of_any_attitude():
    """v13: the robot's own cameras are rolled and move; a model camera turned about all its axes."""
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    try:
        renderer = mujoco.Renderer(m, 240, 320)
    except (RuntimeError, ImportError, mujoco.FatalError) as e:  # no OpenGL here
        pytest.skip(f"no renderer: {e!r}")
    eye = np.array([0.20, 0.10, 1.10])
    z = (POINT + [0.02, -0.01, 0.0] - eye) / np.linalg.norm(POINT + [0.02, -0.01, 0.0] - eye)  # forward, a little off the ball
    x = np.cross(z, [0.3, -0.8, 0.5])
    x /= np.linalg.norm(x)
    axes = np.column_stack([x, np.cross(z, x), z])  # x right, y down, z forward
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (axes @ np.diag([1.0, -1.0, -1.0])).flatten())  # MuJoCo's: y up, looking along -z
    m.cam_pos[0], m.cam_quat[0], m.cam_fovy[0] = eye, quat, 77.0
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera="fixed")
    u, v, radius = hole_marker.project_pose(POINT, eye, axes, 77.0, 320, 240)
    assert np.abs(centroid(renderer.render()) - (u, v)).max() < 0.6
    renderer.close()
    depth = float(z @ (POINT - eye))
    assert radius == pytest.approx(120 / np.tan(np.radians(38.5)) * hole_marker.RIM / depth, abs=0.01)
    assert hole_marker.project_pose(eye - 0.5 * z, eye, axes, 77.0, 320, 240) is None  # behind the camera
    assert hole_marker.project_pose(eye + 0.3 * z + 0.6 * x, eye, axes, 77.0, 320, 240) is None  # out of the image


def test_a_near_ring_is_drawn_larger_and_never_smaller_than_the_views():
    image = np.zeros((240, 320, 3), np.uint8)
    least = hole_marker.RING["wrist"][0]
    for asked, drawn in ((2.0, least), (12.0, 12.0)):
        v, u = np.nonzero(hole_marker.draw(image, (160.5, 120.5), "wrist", asked).any(axis=2))
        assert np.hypot(u - 160, v - 120).mean() == pytest.approx(drawn, abs=0.3)
