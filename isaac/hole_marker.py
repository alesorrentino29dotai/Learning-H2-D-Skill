"""v10's hole marker: a ring drawn by software on the images of the two fixed cameras; v13: on the
images of the robot's own two (the head's, the right wrist's: project_pose).

A laboratory's software names the hole ("B7"); a vision module that knows where the rack stands
turns the name into a pixel and draws a ring there, on the scene image and on the rack's close-up,
before the policy sees them. The policy is told "the hole circled in cyan" and reads
nothing printed: v9's labels work in simulation, but a real rack's print, the hand and the tubes
that cover it, and a wrong hole that nothing shows before the tube is in it, are another matter.
The ring is drawn over whatever is there (a hand, a tube): an overlay knows no occlusion.

Here only the camera geometry and the drawing, with numpy alone: rack_task.py (the simulated
scene, where the ring's place comes from the rack's pose with an error) and h2d_openpi.py (the
training samples, in openpi's image, which has no simulator) both use it.
"""

from __future__ import annotations

import numpy as np

# cyan: the caps are red, blue, white, black, lavender and yellow, the table's mat is green
NAME, COLOR = "cyan", (0, 255, 255)
# radius and thickness of the ring, pixels: about the holes' pitch across (18 mm: 9 pixels in the
# scene image, 12 in the rack's), so that the ring goes round the hole and its neighbours stay out
RING = {"scene": (5.0, 2.0), "rack": (7.0, 2.0), "head": (5.0, 2.0), "wrist": (5.0, 2.0)}
# v13, the robot's own cameras: the wrist's comes within 10 cm of the hole, where a ring of a fixed
# 5 pixels would sit inside it. The ring is the image of a circle of RIM's radius about the hole
# (half the holes' pitch and a little more), and never smaller than RING's: in the head's image,
# 4 pixels a hole, it is that small ring, which says where on the rack and not which hole.
RIM = 0.010  # m
NEAR = 0.03  # m: nearer to the camera than this (or behind it), no ring


def project(point, eye, forward, fovy: float, width: int, height: int) -> tuple[float, float]:
    """Pixel (u to the right, v down) of a world point in a camera without roll: `forward` its
    viewing direction, its image's up in the vertical plane through it, `fovy` in degrees."""
    forward = np.asarray(forward, float) / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    p = np.asarray(point, float) - np.asarray(eye, float)
    scale = height / 2 / np.tan(np.radians(fovy) / 2) / float(p @ forward)
    return round(float(width / 2 + scale * (p @ right)), 2), round(float(height / 2 - scale * (p @ up)), 2)


def project_pose(point, eye, axes, fovy: float, width: int, height: int) -> tuple[float, float, float] | None:
    """Pixel of a world point in a camera of any attitude (`axes`: its x to the image's right, y down
    and z forward, as columns), and the radius in pixels of a circle of RIM's about the point, facing
    the camera. None if the point is behind the camera or nearer than NEAR, or the circle wholly
    outside the image."""
    p = np.asarray(axes, float).T @ (np.asarray(point, float) - np.asarray(eye, float))
    if p[2] < NEAR:
        return None
    focal = height / 2 / np.tan(np.radians(fovy) / 2)
    u, v, radius = width / 2 + focal * p[0] / p[2], height / 2 + focal * p[1] / p[2], focal * RIM / p[2]
    if not (-radius < u < width + radius and -radius < v < height + radius):
        return None
    return round(float(u), 2), round(float(v), 2), round(float(radius), 2)


def draw(image: np.ndarray, uv, view: str, radius: float = 0.0) -> np.ndarray:
    """A copy of an image (h, w, 3, uint8) with `view`'s ring (RING) round the pixel `uv`; the part
    of the ring that falls outside the image is left out. `radius`: the ring's, if larger than RING's."""
    least, thickness = RING[view]
    radius = max(least, radius)
    out = np.array(image)
    v, u = np.mgrid[:out.shape[0], :out.shape[1]]
    # a pixel's centre is half a pixel into it
    out[np.abs(np.hypot(u + 0.5 - uv[0], v + 0.5 - uv[1]) - radius) <= thickness / 2] = COLOR
    return out
