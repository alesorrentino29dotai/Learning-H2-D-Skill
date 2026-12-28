"""The policy's closed loop (isaac/pi05_mujoco.py) as the evaluators run it: what a policy is sent, and when images are made."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac"))
import pi05_mujoco as P
import rack_task as T


class Hold:
    """A policy that keeps the arm where it is and the hand open."""

    def __init__(self):
        self.requests = []

    def infer(self, request: dict) -> dict:
        self.requests.append(request)
        return {"actions": np.tile([*request["observation/joint_position"], 0.0], (16, 1))}


def v12_spec() -> dict:
    spec = T.sample_spec(np.random.default_rng(7), colors=True, labels=True, visual=True, rigid=True) | {"round": True}
    return T.with_robot_cameras(spec)


def run(tmp_path, monkeypatch, every_frame: bool) -> tuple[dict, Hold, int]:
    calls, views = [], T.Scene.views

    def counted(scene, q):
        calls.append(scene.d.time)
        return views(scene, q)

    monkeypatch.setattr(T.Scene, "views", counted)
    policy = Hold()
    result = P.episode(policy, v12_spec(), 0, tmp_path, False, "test", max_time=1.0, positions=True, tactile="on",
                       every_frame=every_frame)
    return result, policy, len(calls)


def test_images_made_only_when_the_policy_is_asked_leave_the_episode_as_it_was(tmp_path, monkeypatch):
    """A slow renderer (rack_isaac.RenderedScene) is asked only for the frames sent to the policy:
    the physics, and so the result, are those of the loop that renders every frame."""
    all_frames, _, rendered_all = run(tmp_path, monkeypatch, True)
    asked_only, policy, rendered_asked = run(tmp_path, monkeypatch, False)
    timing = {"latency_ms"}  # the one field that is not the episode's
    assert {k: v for k, v in asked_only.items() if k not in timing} == {k: v for k, v in all_frames.items() if k not in timing}
    assert asked_only["time_s"] >= 1.0
    assert rendered_all == round(1.0 * T.POLICY_HZ) and rendered_asked == len(policy.requests) == 2


def test_a_v12_policy_is_sent_the_robots_two_cameras_and_no_third(tmp_path, monkeypatch):
    _, policy, _ = run(tmp_path, monkeypatch, False)
    request = policy.requests[0]
    assert request["observation/exterior_image_1_left"].shape == request["observation/wrist_image_left"].shape == (224, 224, 3)
    assert "observation/exterior_image_2_left" not in request
    assert request["observation/tactile"].shape == (12,) and request["observation/joint_position"].shape == (7,)
    assert request["prompt"].startswith("take the tube with the ") and " into hole " in request["prompt"]


def test_images_of_different_heights_stand_side_by_side():
    head, wrist = np.full((224, 272, 3), 9, np.uint8), np.full((240, 320, 3), 7, np.uint8)
    row = P.side_by_side(head, wrist)
    assert row.shape == (240, 592, 3)
    assert (row[:224, :272] == 9).all() and (row[224:, :272] == 0).all() and (row[:, 272:] == 7).all()
