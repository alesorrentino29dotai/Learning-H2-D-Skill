"""Visual randomization of the rack task (v11): what a policy trained on rendered images only
must not depend on, if it is to work on a real bench it has never seen. Drawn per episode on
top of rack_task.sample_spec's own ranges and kept in the episode's spec under "visual".

What the published sim-only policies found to matter, in their order (the research summary;
their numbers, not measured here): where the cameras are and how high the table is, about twice
as much as lights and backgrounds. So:
- "camera": the scene camera's pose and field of view, far wider than rack_task.CAMERA_JITTER
  (a camera put on a tripod by hand, not a calibrated one). The rack's close-up shares its eye;
- "wrist": the wrist camera's mount on the hand, a few millimetres (a bracket, not a CAD pose);
- "table_dz": the table's height. Physics too: the whole episode is recorded on that table.
  The scripted pinch holds over more than the range (30 v11 episodes of seed 7 at a fixed offset:
  26, 26, 29, 30 kept at -30, -20, +20, +30 mm);
- "look", for the renderer that can show it (rack_isaac.py's "rtx" look; MuJoCo's flat images
  ignore it): the colours of the table, the floor and the room, the room's light and the lamp's
  direction, strength and colour, the camera's exposure.

v12 replaces the bench cameras by the robot's own ("robot", robot_cameras below): then "camera"
and "wrist" move nothing, the rest holds.

All ranges are estimates of what a bench can be, not measured on one. `sample(rng)` draws the
parameters; rack_task.sample_spec(..., visual=True) draws them last, from a generator of their
own, so that the rest of a spec is that of the same seed without them.
"""

from __future__ import annotations

import numpy as np

CAMERA = {"lookat": 0.03, "azimuth": 10.0, "elevation": 6.0, "distance": 0.06, "fovy": 4.0}  # m, deg: +- each
WRIST = 0.006  # m, +- along each axis of the hand: the wrist camera's eye
TABLE_DZ = 0.025  # m, +-
# table tops: laminate and wood tones, each drawn within +- TINT of one of these (display values)
TABLES = {"wood": (0.62, 0.46, 0.30), "white": (0.90, 0.90, 0.88), "grey": (0.55, 0.57, 0.60),
          "steel": (0.70, 0.72, 0.74), "blue": (0.30, 0.45, 0.62), "green": (0.45, 0.60, 0.50), "black": (0.12, 0.12, 0.13)}
FLOORS = {"grey": (0.50, 0.50, 0.52), "beige": (0.72, 0.66, 0.56), "blue": (0.25, 0.40, 0.55),
          "dark": (0.20, 0.20, 0.22), "light": (0.85, 0.85, 0.85)}
ROOMS = {"white": (0.92, 0.92, 0.90), "warm": (0.90, 0.84, 0.74), "cool": (0.78, 0.84, 0.92), "grey": (0.60, 0.62, 0.64)}
TINT = 0.06
ROUGHNESS = (0.25, 0.9)  # of the table top: from a shiny laminate to a matte one
ROOM_LIGHT = (0.5, 1.4)  # x the "rtx" look's dome
LAMP = (0.4, 1.5)  # x its distant light
LAMP_ELEVATION = (35.0, 85.0)  # deg above the horizon; its azimuth is any
TEMPERATURE = (3200.0, 7000.0)  # K, of the lamp: from warm bulbs to daylight tubes
EXPOSURE = (-0.4, 0.3)  # stops, of the camera
# v12, the robot's own cameras (rack_task.HEAD_CAMERA and WRIST_CAMERA), under "visual" / "robot".
# The head: how far down the neck looks (its joint stops at 0.5236 rad) and a little yaw, as someone
# sets it before a run. The wrist camera's bracket for a Dex5 does not exist yet: its place is
# rack_task's choice, and a bracket made to it will be off by about this much
HEAD_PITCH = (0.42, 0.5236)  # rad, down
HEAD_YAW = 0.05  # rad, +-
WRIST_SHIFT = 0.015  # m, +- along each axis of the wrist link
WRIST_TURN = 5.0  # deg, +- about each axis of the camera


def sample(rng: np.random.Generator) -> dict:
    def pm(r: float) -> float:
        return float(rng.uniform(-r, r))

    def tinted(palette: dict) -> tuple[str, list[float]]:
        name = str(rng.choice(list(palette)))
        return name, [round(float(np.clip(c + pm(TINT), 0.0, 1.0)), 3) for c in palette[name]]

    camera = {"lookat": [round(pm(CAMERA["lookat"]), 4) for _ in range(3)]} | {
        k: round(pm(CAMERA[k]), 3) for k in ("azimuth", "elevation", "distance", "fovy")}
    table, floor, room = tinted(TABLES), tinted(FLOORS), tinted(ROOMS)
    return {
        "camera": camera,
        "wrist": [round(pm(WRIST), 4) for _ in range(3)],
        "table_dz": round(pm(TABLE_DZ), 4),
        "look": {
            "table": table[1], "table_name": table[0], "table_roughness": round(float(rng.uniform(*ROUGHNESS)), 2),
            "floor": floor[1], "room": room[1],
            "room_light": round(float(rng.uniform(*ROOM_LIGHT)), 3), "lamp": round(float(rng.uniform(*LAMP)), 3),
            "lamp_azimuth": round(float(rng.uniform(-180.0, 180.0)), 1), "lamp_elevation": round(float(rng.uniform(*LAMP_ELEVATION)), 1),
            "temperature": round(float(rng.uniform(*TEMPERATURE)), -1), "exposure": round(float(rng.uniform(*EXPOSURE)), 2),
        },
    }


def robot_cameras(seed: int) -> dict:
    """Where the robot's own cameras are in an episode, from the episode's seed alone: an episode
    recorded without them (v11's, MuJoCo's states) gets the same ones whenever it is rendered."""
    rng = np.random.default_rng([seed, 12])
    return {"head_pitch": round(float(rng.uniform(*HEAD_PITCH)), 4), "head_yaw": round(float(rng.uniform(-HEAD_YAW, HEAD_YAW)), 4),
            "wrist_shift": [round(float(rng.uniform(-WRIST_SHIFT, WRIST_SHIFT)), 4) for _ in range(3)],
            "wrist_turn": [round(float(rng.uniform(-WRIST_TURN, WRIST_TURN)), 2) for _ in range(3)]}
