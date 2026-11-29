"""Manipulation tools for an agent, on the same MCP server as Unitree's navigation tools.

Same division of labour as Unitree's `r1d_sandwich` skill: the agent looks at camera images,
decides where a hand should go and says so in robot-frame coordinates; this local service
owns inverse kinematics, speed limits and the checks. The agent gets no ground truth: object
positions come from `locate`, which reads the depth at a pixel it picked, as a stereo or
depth camera would.

Robot frame: origin on the floor under the centre of the base, x forward, y left, z up, metres.
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
from mcp.server.fastmcp import Image as McpImage
from PIL import Image, ImageDraw

from h2d_skill.sim import constants as C
from sim_backend import CAMERA_SIZE, LIFT_RANGE, SimBackend

CAMERAS = {"head": "head", "left_wrist": "wrist_left", "right_wrist": "wrist_right"}
WORKSPACE = {"x": (0.05, 0.85), "y": (-0.75, 0.75), "z": (0.25, 1.75)}  # allowed grasp-point targets
ARRIVED = 0.025  # m; the soft arm servos leave the loaded hand a centimetre or two low


def _side(side: str) -> str:
    if side not in C.SIDES:
        raise ValueError(f"side must be one of {C.SIDES}")
    return side


def _grid(image: np.ndarray, step: int = 80) -> bytes:
    """JPEG of the frame with a labelled pixel grid, so that pixels can be named."""
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    h, w = image.shape[:2]
    for u in range(step, w, step):
        draw.line([(u, 0), (u, h)], fill=(255, 255, 0), width=1)
        draw.text((u + 2, 2), str(u), fill=(255, 255, 0))
    for v in range(step, h, step):
        draw.line([(0, v), (w, v)], fill=(255, 255, 0), width=1)
        draw.text((2, v + 2), str(v), fill=(255, 255, 0))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def register(mcp, backend: SimBackend) -> None:
    """Adds the manipulation tools to a FastMCP server."""

    def arm_report(sim, side: str) -> dict:
        goal = backend.arm_goal[side]
        position = sim.grasp_point(side)
        report = {"side": side, "grasp_point": position.round(3).tolist(),
                  "hand_closure": round(sim.closure[side], 2), "hand_force_n": round(sim.hand_force(side), 1)}
        if goal is not None:
            report["target"] = np.round(goal, 3).tolist()
            report["error_m"] = round(float(np.linalg.norm(position - goal)), 3)
        return report

    @mcp.tool()
    def arm_state() -> dict:
        """Where both hands are: grasp point (between palm and fingers) in the robot frame
        [x forward, y left, z up from the floor, metres], hand closure (0 open, 1 closed), force on
        the hand in newtons (above about 2 N the hand is holding or pushing something), lift
        column height and head pitch."""
        return backend.call(lambda sim: {
            "left": arm_report(sim, "left"), "right": arm_report(sim, "right"),
            "lift_m": round(sim.lift, 3), "head_pitch_deg": round(math.degrees(sim.head), 1)})

    @mcp.tool()
    def arm_move(side: str, x: float, y: float, z: float, timeout_s: float = 12.0) -> dict:
        """Moves the grasp point of one hand ("left" or "right") in a straight line to (x, y, z) in
        the robot frame, at 0.15 m/s, keeping the hand level with its fingers pointing forward.
        The right palm faces left (+y) and the left palm faces right (-y): to grasp an upright
        object, first go beside it on the outer side of that hand (right hand: smaller y), then
        move sideways onto it. Blocks until the hand arrives or the time runs out; `reached`
        false with a large `error_m` means the point is out of reach (move the base or the lift)
        or something is in the way."""
        side = _side(side)
        goal = np.array([x, y, z], dtype=float)
        for axis, value in zip("xyz", goal):
            low, high = WORKSPACE[axis]
            if not low <= value <= high:
                return {"ok": False, "error": f"{axis}={value:.2f} outside the allowed range [{low}, {high}]"}
        backend.arm_goal[side] = goal
        deadline = time.monotonic() + float(np.clip(timeout_s, 1.0, 30.0))
        report = {}
        while time.monotonic() < deadline:
            time.sleep(0.15)
            report = backend.call(lambda sim: {**arm_report(sim, side),
                                               "command_done": bool(np.allclose(sim.arm_target[side], goal, atol=1e-4))})
            if report["command_done"] and report["error_m"] < ARRIVED:
                break
        reached = report.get("error_m", 1.0) < ARRIVED
        return {"ok": True, "reached": reached, **{k: v for k, v in report.items() if k != "command_done"}}

    @mcp.tool()
    def arm_home(side: str) -> dict:
        """Brings one hand back to its rest pose in front of the chest (about x 0.28, y 0.20 for
        the left or -0.20 for the right, 0.09 m above the top of the lift)."""
        side = _side(side)
        lift = backend.call(lambda sim: sim.lift)
        return arm_move(side, 0.28, 0.20 if side == "left" else -0.20, 1.207 + lift)

    @mcp.tool()
    def hand(side: str, closure: float) -> dict:
        """Closes or opens one hand: closure 0 = open, 1 = closed (a firm grasp of a can-sized
        object). Blocks until the fingers have moved, then reports the force on the hand."""
        side = _side(side)
        backend.closure_goal[side] = float(np.clip(closure, 0.0, 1.0))
        time.sleep(1.0)
        return {"ok": True, **backend.call(lambda sim: arm_report(sim, side))}

    @mcp.tool()
    def lift(height_m: float) -> dict:
        """Moves the lift column: 0 is fully up, -0.45 fully down. Shoulders, head and hands go
        up or down by the same amount, also a hand that was sent somewhere with arm_move and
        whatever it holds. Speed 0.10 m/s. Lower it to reach low shelves; raise it
        before driving a long way. Blocks until it arrives."""
        goal = float(np.clip(height_m, *LIFT_RANGE))
        backend.lift_goal = goal
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            time.sleep(0.2)
            if abs(backend.call(lambda sim: sim.env.held_joint("waist_heave_joint")) - goal) < 0.01:
                break
        return {"ok": True, **arm_state()}

    @mcp.tool()
    def head(pitch_deg: float) -> dict:
        """Tilts the head camera: 0 looks straight ahead, positive looks down, at most 30 (about
        12 to see the room while driving, 25 to 30 to see a table or shelf in front of the robot)."""
        backend.head_goal = math.radians(float(np.clip(pitch_deg, -45.0, 30.0)))
        time.sleep(0.8)
        return {"ok": True, "head_pitch_deg": round(math.degrees(backend.call(lambda sim: sim.head)), 1)}

    @mcp.tool()
    def look(camera: str = "head") -> list:
        """A fresh 640x480 image from "head", "left_wrist" or "right_wrist", with a yellow pixel
        grid every 80 pixels (u across, v down). Use the pixel coordinates with `locate`."""
        if camera not in CAMERAS:
            return [{"ok": False, "error": f"camera must be one of {list(CAMERAS)}"}]
        image = backend.call(lambda sim: sim.env._render_camera(CAMERAS[camera]))
        return [{"ok": True, "camera": camera, "width": CAMERA_SIZE[1], "height": CAMERA_SIZE[0]},
                McpImage(data=_grid(image), format="jpeg")]

    @mcp.tool()
    def locate(camera: str, u: int, v: int) -> dict:
        """The 3D point seen at pixel (u, v) of a camera image, in the robot frame
        [x forward, y left, z up from the floor, metres]: the surface point there, from the depth
        of that camera. Aim at the middle of the object. For an upright can, the point is on
        the side facing the camera: its centre is about 0.02 m further away."""
        if camera not in CAMERAS:
            return {"ok": False, "error": f"camera must be one of {list(CAMERAS)}"}
        h, w = CAMERA_SIZE
        if not (0 <= u < w and 0 <= v < h):
            return {"ok": False, "error": f"pixel outside the {w}x{h} image"}

        def read(sim):
            device = sim.depth[CAMERAS[camera]]
            _, depth = device.render(sim.env.data, rgb=False)
            patch = depth[max(v - 1, 0): v + 2, max(u - 1, 0): u + 2]
            if not np.isfinite(patch).any():
                return None
            d = float(np.nanmedian(patch))
            cam = sim.env.model.camera(CAMERAS[camera]).id
            rot = sim.env.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            ray = np.array([(u - device.cx) / device.fx, (v - device.cy) / device.fy, 1.0]) * d
            return sim.to_robot(sim.env.data.cam_xpos[cam] + rot @ ray)

        point = backend.call(read)
        if point is None:
            return {"ok": False, "error": "nothing within 8 m at that pixel"}
        return {"ok": True, "point": point.round(3).tolist(), "frame": "robot: x forward, y left, z up from floor"}
