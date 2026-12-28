"""v11's visual randomization (isaac/visual_rand.py) as rack_task applies it: what a spec keeps, the cameras, the table."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac"))
import grasp_mujoco as G
import rack_task as T
import visual_rand


def specs(n: int = 40, **kwargs) -> list[dict]:
    rng = np.random.default_rng(3)
    return [T.sample_spec(rng, colors=True, rand=True, labels=True, **kwargs) for _ in range(n)]


def test_the_rest_of_a_spec_is_that_of_the_same_seed():
    plain = T.sample_spec(np.random.default_rng(5), colors=True, rand=True, labels=True)
    v11 = T.sample_spec(np.random.default_rng(5), colors=True, rand=True, labels=True, visual=True, rigid=True)
    assert {k for k in v11 if v11[k] != plain.get(k)} == {"visual", "rigid", "rand"}
    assert {k for k in v11["rand"] if v11["rand"][k] != plain["rand"][k]} == {"rack_solref"}  # stiff: the one draw that changes


def test_stiff_rack_contacts_and_ranges():
    for spec in specs(visual=True, rigid=True):
        lo, hi = (round(v, 4) for v in T.domain_rand.RACK_TIMECONST_RIGID)
        assert lo <= spec["rand"]["rack_solref"] <= hi
        v = spec["visual"]
        assert abs(v["table_dz"]) <= visual_rand.TABLE_DZ and all(abs(c) <= visual_rand.WRIST for c in v["wrist"])
        assert all(0.0 <= c <= 1.0 for key in ("table", "floor", "room") for c in v["look"][key])


def test_the_scene_camera_moves_and_the_rack_close_up_keeps_its_frame():
    """Wherever the camera stands, the close-up shows the same width of bench about the rack's
    place on that table: the rack and its labels stay in it."""
    plain = T.sample_spec(np.random.default_rng(5), colors=True, labels=True)
    nominal = T.cameras(plain | {"camera": dict.fromkeys(T.CAMERA_JITTER, 0.0)})["rack"]
    width = np.tan(np.radians(nominal["fovy"]) / 2) * np.linalg.norm(T.rack_target({}) - nominal["eye"])
    assert T.cameras(plain)["rack"]["fovy"] == T.RACK_VIEW["fovy"]  # without "visual": v9's camera, unchanged
    eyes = []
    for spec in specs(visual=True):
        rack, target = T.cameras(spec)["rack"], T.rack_target(spec)
        assert target[2] == T.table_z(spec) + T.RACK_VIEW["lookat_z"]
        distance = np.linalg.norm(target - rack["eye"])
        assert np.allclose(rack["eye"] + distance * rack["forward"], target)
        assert np.isclose(np.tan(np.radians(rack["fovy"]) / 2) * distance, width)
        eyes.append(rack["eye"])
    assert np.ptp(eyes, axis=0).min() > 0.05  # the camera really is somewhere else every time


def test_the_table_and_the_wrist_camera_are_where_the_spec_says():
    spec = specs(1, visual=True)[0] | {"round": True}
    spec["visual"]["table_dz"], spec["visual"]["wrist"] = -0.02, [0.005, 0.0, 0.0]
    table = G.RACK["table_z"]
    scene = T.Scene(spec)
    try:
        assert G.RACK["table_z"] == table  # the module's own value is put back
        assert np.isclose(scene.place["base_z"], table - 0.02 + T.L.RACK_D13.plate)
        assert np.isclose(scene.rack_target[2], table - 0.02 + T.RACK_VIEW["lookat_z"])
        assert np.allclose(scene.wrist_shift, [0.005, 0.0, 0.0])
        q = scene.robot.observe().q
        scene.views(q)
        shifted = np.array(scene.hand_cam.lookat) - scene.hand_cam.distance * _forward(scene.hand_cam)
        scene.wrist_shift = np.zeros(3)
        scene.views(q)
        plain = np.array(scene.hand_cam.lookat) - scene.hand_cam.distance * _forward(scene.hand_cam)
        assert np.isclose(np.linalg.norm(shifted - plain), 0.005, atol=1e-6)
    finally:
        scene.close()


def _forward(view) -> np.ndarray:
    az, el = np.radians(view.azimuth), np.radians(view.elevation)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def test_the_robots_own_cameras_come_from_the_seed_and_change_nothing_else():
    """v12: an episode recorded for the bench's cameras is the same episode seen by the robot's."""
    spec = specs(1, visual=True, rigid=True)[0]
    v12 = T.with_robot_cameras(spec)
    assert v12 == T.with_robot_cameras(spec) and "robot" not in spec["visual"]
    assert {k: v for k, v in v12.items() if k != "visual"} == {k: v for k, v in spec.items() if k != "visual"}
    assert {k: v for k, v in v12["visual"].items() if k != "robot"} == spec["visual"]
    robot = v12["visual"]["robot"]
    assert visual_rand.HEAD_PITCH[0] <= robot["head_pitch"] <= visual_rand.HEAD_PITCH[1] and abs(robot["head_yaw"]) <= visual_rand.HEAD_YAW
    assert all(abs(c) <= visual_rand.WRIST_SHIFT for c in robot["wrist_shift"]) and all(abs(a) <= visual_rand.WRIST_TURN for a in robot["wrist_turn"])


def test_the_wrist_camera_keeps_the_pinch_point_in_its_image():
    """Wherever the bracket ends up within visual_rand's range, what the fingers hold is in view."""
    fy = T.WRIST_CAMERA["size"][0] / 2 / np.tan(np.radians(T.WRIST_CAMERA["fovy"]) / 2)
    for seed in range(200):
        pose = T.wrist_camera_pose(visual_rand.robot_cameras(seed))
        assert np.allclose(pose[:, :3].T @ pose[:, :3], np.eye(3), atol=1e-9)
        x, y, z = pose[:, :3].T @ (np.array(T.WRIST_CAMERA["target"]) - pose[:, 3])
        assert z > 0.1 and abs(fy * x / z) < 0.6 * T.WRIST_CAMERA["size"][1] / 2 and abs(fy * y / z) < 0.6 * T.WRIST_CAMERA["size"][0] / 2


def test_the_robots_cameras_ride_the_robot_and_see_the_rack():
    """The head's crop and the wrist's image, of their sizes; the head's camera on the body under the
    neck with the episode's neck angles in it, the wrist's on the wrist; the rack inside the crop."""
    spec = T.with_robot_cameras(specs(1, visual=True, rigid=True)[0])
    scene = T.Scene(spec)
    m, d = scene.m, scene.d
    head, wrist = scene.views({})
    left, top, right, bottom = T.HEAD_CAMERA["crop"]
    assert head.shape == (bottom - top, right - left, 3) and wrist.shape == (*T.WRIST_CAMERA["size"], 3) and scene.rack_view() is None
    assert m.body(scene.mounts["wrist"]["body"]).name == T.WRIST_CAMERA["link"]
    assert m.body(scene.mounts["head"]["body"]).name not in T.HEAD_CAMERA["hidden"]
    # the same eye as with the neck's joints really turned
    turned = T.mujoco.MjData(m)
    for joint, key in zip(T.HEAD_CAMERA["joints"], ("head_pitch", "head_yaw")):
        turned.qpos[m.joint(joint).qposadr[0]] = spec["visual"]["robot"][key]
    T.mujoco.mj_kinematics(m, turned)
    link, pose = m.body(T.HEAD_CAMERA["link"]).id, np.array(T.HEAD_CAMERA["pose"])
    eye, axes = T.camera_world(d, scene.mounts["head"])
    assert np.allclose(eye, turned.xmat[link].reshape(3, 3) @ pose[:, 3] + turned.xpos[link], atol=1e-6)
    # the rack's centre, in the head camera's whole image and then in its crop
    height, width = T.HEAD_CAMERA["size"]
    f = height / 2 / np.tan(np.radians(T.HEAD_CAMERA["fovy"]) / 2)
    x, y, z = axes.T @ (np.array([*spec["rack_xy"], T.table_z(spec) + 0.05]) - eye)
    u, v = width / 2 + f * x / z, height / 2 + f * y / z
    assert z > 0 and left + 40 < u < right - 40 and top + 40 < v < bottom - 20
    scene.close()


def test_the_software_ring_goes_round_the_hole_in_the_robots_own_cameras():
    """v13: where the ring is drawn is where MuJoCo's own cameras of the scene see the hole."""
    import hole_marker
    import mujoco

    spec = T.with_robot_cameras(specs(1, visual=True, rigid=True)[0] | {"round": True}) | {"overlay": True}
    scene = T.Scene(spec)
    m, d = scene.m, scene.d
    hole = T.estimated_hole(spec, error=False)
    assert np.abs(hole[:2] - scene.place["hole"]).max() < 1e-9  # the scene's own hole, from the rack as built
    for name, view in (("head", "head"), ("wrist_right", "wrist")):  # the mounts are the model's cameras
        eye, axes = T.camera_world(d, scene.mounts[view])
        cam = m.camera(name).id
        assert np.abs(eye - d.cam_xpos[cam]).max() < 1e-9
        assert np.abs(axes - d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])).max() < 1e-9
    true, drawn = T.robot_marks(spec, d, scene.mounts, error=False), T.robot_marks(spec, d, scene.mounts)
    left, top, right, bottom = T.HEAD_CAMERA["crop"]
    assert 0 < true["head"][0] < right - left and 0 < true["head"][1] < bottom - top
    # the head's: the rack's estimate alone, 2 mm of a hole 5 pixels wide; a ring as the views have it
    assert np.hypot(drawn["head"][0] - true["head"][0], drawn["head"][1] - true["head"][1]) < 3.0
    head, _ = scene.views(scene.robot.observe().q)
    cyan = (head == hole_marker.COLOR).all(axis=2)
    v, u = np.nonzero(cyan)
    assert len(u) > 10 and abs(u.mean() + 0.5 - drawn["head"][0]) < 1.0 and abs(v.mean() + 0.5 - drawn["head"][1]) < 1.0
    plain = T.Scene({k: v for k, v in spec.items() if k != "overlay"})
    assert not (plain.views(plain.robot.observe().q)[0] == hole_marker.COLOR).all(axis=2).any()  # v12: no ring
    assert T.prompt(spec).endswith("the hole circled in cyan")
    # the wrist's ring moves with the hand: the arm turned, another pixel (or out of the image)
    arm = m.joint(scene.config["arm"][0]).qposadr[0]
    before = T.robot_marks(spec, d, scene.mounts)["wrist"]
    d.qpos[arm] += 0.3
    mujoco.mj_kinematics(m, d)
    assert T.robot_marks(spec, d, scene.mounts)["wrist"] != before or before is None
    assert T.robot_marks(spec, d, scene.mounts)["head"] == drawn["head"]  # the head does not move with the arm
    scene.close()
    plain.close()


def test_the_wrists_ring_stays_within_half_a_pitch_of_the_hole():
    """OVERLAY_WRIST: at the distances the wrist camera carries the tube at, the ring names the right hole."""
    off = []
    for spec in specs(60, visual=True, rigid=True):
        spec = T.with_robot_cameras(spec)
        rng = np.random.default_rng(spec["seed"] + 223)
        shift, turn = rng.normal(0.0, T.OVERLAY_WRIST["shift"], 3), np.radians(rng.normal(0.0, T.OVERLAY_WRIST["turn"], 3))
        rack = T.estimated_hole(spec) - T.estimated_hole(spec, error=False)
        off.append(np.hypot(*(rack[:2] + shift[:2] + 0.30 * turn[:2])))  # across the view, 30 cm from the hole
    assert np.median(off) < 0.006 and np.mean(np.array(off) > 0.009) < 0.05
