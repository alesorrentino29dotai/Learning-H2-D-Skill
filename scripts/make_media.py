"""Regenerates the images and animations of the README from the simulation.

    MUJOCO_GL=egl uv run python scripts/make_media.py
    MUJOCO_GL=egl uv run python scripts/make_media.py --only navigation sensors

Everything is rendered from scripted episodes with fixed seeds, so the files are
reproducible up to the GPU's rasterisation. Writes `docs/preview.png` and `docs/media/`.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from h2d_skill.deploy.perturbations import COMBINED, NOMINAL
from h2d_skill.deploy.sim import DeploySim
from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.sim.sensors import CHASSIS_DEPTH_CAMERA, DepthCamera, Lidar2D
from h2d_skill.training.envs import ROBOT_RADIUS, ROOM_X, ROOM_Y, make_env
from h2d_skill.training.experts import make_expert

DOCS = Path(__file__).resolve().parents[1] / "docs"
MEDIA = DOCS / "media"

PICK_SEED = 0
NAV_SEED = 3
GIF_FPS = 10
HERO_AZIMUTH = 215  # deg, free camera of docs/preview.png
BAND = 20  # px, height of the caption band above each panel
FONT = ImageFont.load_default(size=13)
PATH_RGBA = (0.10, 0.45, 1.00, 1.0)
TRAIL_RGBA = (1.00, 0.55, 0.05, 1.0)
GOAL_RGBA = (0.10, 0.80, 0.25, 1.0)


# ------------------------------------------------------------------ rendering
class FreeView:
    """Offscreen renderer with a free camera and optional line overlays in the scene."""

    def __init__(self, model: mujoco.MjModel, height: int, width: int):
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    def look(self, lookat, distance: float, azimuth: float, elevation: float) -> None:
        self.camera.lookat[:] = lookat
        self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation

    def render(self, data: mujoco.MjData, lines=(), discs=()) -> np.ndarray:
        """`lines`: (points (N, 3), width, rgba); `discs`: (centre, radius, rgba)."""
        self.renderer.update_scene(data, camera=self.camera)
        scene = self.renderer.scene
        for points, width, rgba in lines:
            for a, b in zip(points, points[1:]):
                if scene.ngeom >= scene.maxgeom or np.allclose(a, b):
                    continue
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                    np.eye(3).reshape(-1), np.array(rgba, dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                                     np.asarray(a, float), np.asarray(b, float))
                scene.ngeom += 1
        for centre, radius, rgba in discs:
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, 0.004, 0.0]),
                                np.asarray(centre, float), np.eye(3).reshape(-1), np.array(rgba, dtype=np.float32))
            scene.ngeom += 1
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((width, height), Image.LANCZOS))


def captioned(image: np.ndarray, text: str) -> np.ndarray:
    """Adds a dark band with `text` above the image."""
    band = Image.new("RGB", (image.shape[1], BAND), (28, 30, 34))
    ImageDraw.Draw(band).text((6, 2), text, fill=(235, 235, 235), font=FONT)
    return np.concatenate([np.asarray(band), image], axis=0)


def save_png(path: Path, image: np.ndarray) -> None:
    Image.fromarray(image).save(path, optimize=True)
    report(path)


def save_gif(path: Path, frames: list[np.ndarray], colors: int = 256, hold: int = 12) -> None:
    """One palette for the whole animation and no dithering: small files, no flicker."""
    step = max(1, len(frames) // 8)
    mosaic = Image.fromarray(np.concatenate(frames[::step], axis=1))
    # Half of the palette from the pixels, half from the distinct colours: median cut on the
    # pixels alone spends everything on floor and walls and fades the can, the target and the path.
    distinct = np.unique((np.asarray(mosaic).reshape(-1, 3) >> 3 << 3) + 4, axis=0).astype(np.uint8)
    halves = [mosaic, Image.fromarray(distinct[None])]
    half = colors // 2
    entries = [h.quantize(half, method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * half] for h in halves]
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries[0] + entries[1])
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [1000 // GIF_FPS] * len(images)
    durations[-1] *= hold  # pause on the last frame before looping
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    report(path)


def report(path: Path) -> None:
    print(f"{path.relative_to(DOCS.parent)}  {path.stat().st_size / 1024:.0f} kB")


def nav_scene(seed: int = NAV_SEED):
    env = make_env("navigate")
    env.reset(seed=seed)
    expert = make_expert(env)
    expert.reset()
    return env, expert


def on_floor(points_xy, z: float = 0.02) -> np.ndarray:
    points_xy = np.atleast_2d(points_xy)
    return np.column_stack([points_xy, np.full(len(points_xy), M.FLOOR_Z + z)])


# ---------------------------------------------------------------- pick and place
def pick_place() -> None:
    env = make_env("pick_place")
    obs, _ = env.reset(seed=PICK_SEED)
    expert = make_expert(env)
    expert.reset()
    sign = 1.0 if env.side == "left" else -1.0
    view = FreeView(env.model, 720, 960)
    # From the front corner on the side of the working arm, so that the arm does not hide the can.
    view.look((0.42, 0.0, 0.95), 1.75, 180 - sign * 52, -20)

    can_z0 = env.can_pos[2]
    frames, strip, success, step = [], None, False, 0
    while not expert.done and step < env.max_episode_steps:
        obs, _, terminated, _, _ = env.step(expert.act())
        success = success or terminated
        if step % (C.FPS // GIF_FPS) == 0:
            frames.append(resize(view.render(env.data), 480, 360))
        if strip is None and env.can_pos[2] > can_z0 + 0.01:  # the can has just left the table
            strip = np.concatenate([captioned(obs["pixels"][cam], cam) for cam in C.CAMERAS], axis=1)
        step += 1
    view.close()
    env.close()
    print(f"pick_place: seed {PICK_SEED}, side {env.side}, {step} steps, success={success}")
    if not success or strip is None:
        raise RuntimeError("the scripted pick-and-place episode failed: choose another seed")
    save_gif(MEDIA / "pick_place.gif", frames)
    save_png(MEDIA / "pick_place_cameras.png", strip)


# ------------------------------------------------------------------ navigation
def navigation() -> None:
    env, expert = nav_scene()
    size = 264
    top = FreeView(env.model, 2 * size, 2 * size)
    span = ROOM_X[1] - ROOM_X[0] + 0.5
    env.model.vis.global_.fovy = 10  # free camera only: from far away, so the view is nearly orthographic
    fovy = math.radians(env.model.vis.global_.fovy)
    top.look((*M.ROOM_CENTER, 0.0), span / 2 / math.tan(fovy / 2), 90, -90)

    path = on_floor(expert.path[::3])
    path = np.vstack([path, on_floor(env.goal[:2])])
    goal = [(on_floor(env.goal[:2], 0.01)[0], 0.16, GOAL_RGBA)]
    trail = [env.base_pose()[:2]]
    frames, success, step = [], False, 0
    every = 2 * C.FPS // GIF_FPS  # played at twice the real speed
    while not expert.done and step < env.max_episode_steps:
        obs, _, terminated, _, _ = env.step(expert.act())
        success = success or terminated
        trail.append(env.base_pose()[:2])
        if step % every == 0:
            lines = [(path, 0.05, PATH_RGBA), (on_floor(trail[::3], 0.04), 0.06, TRAIL_RGBA)]
            left = captioned(resize(top.render(env.data, lines, goal), size, size),
                             "top view: A* path, driven track")
            right = captioned(resize(obs["pixels"]["head"], size * 4 // 3, size), "head camera (2x speed)")
            frames.append(np.concatenate([left, right], axis=1))
        step += 1
    top.close()
    env.close()
    print(f"navigate: seed {NAV_SEED}, {step} steps, success={success}")
    if not success:
        raise RuntimeError("the scripted navigation episode failed: choose another seed")
    save_gif(MEDIA / "navigation.gif", frames)


# -------------------------------------------------------------- chassis sensors
def _depth_colours(depth: np.ndarray, range_max: float) -> np.ndarray:
    """Near is warm, far is cold, invalid (beyond range) is black."""
    anchors = np.array([[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84]], float)
    t = np.clip(np.nan_to_num(depth, nan=range_max) / range_max, 0, 1) * (len(anchors) - 1)
    lo = np.minimum(t.astype(int), len(anchors) - 2)
    rgb = anchors[lo] + (anchors[lo + 1] - anchors[lo]) * (t - lo)[..., None]
    rgb[~np.isfinite(depth)] = 0
    return rgb.astype(np.uint8)


def sensors() -> None:
    env, expert = nav_scene()
    for _ in range(3 * C.FPS):  # three seconds into the episode, away from the start pose
        env.step(expert.act())
    model, data = env.model, env.data

    lidar = Lidar2D(model, data)
    ranges = lidar.scan()
    origin = data.site_xpos[lidar.site].copy()
    rot = data.site_xmat[lidar.site].reshape(3, 3)
    hit = np.isfinite(ranges)
    hits = origin + (lidar._local[hit] * ranges[hit, None]) @ rot.T

    size, scale = 420, 3  # drawn at 3x and downsampled, for smooth edges
    margin = 0.35
    ppm = size * scale / (ROOM_X[1] - ROOM_X[0] + 2 * margin)

    def px(x: float, y: float) -> tuple[float, float]:
        return (x - ROOM_X[0] + margin) * ppm, (ROOM_Y[1] + margin - y) * ppm

    def box(cx, cy, hx, hy) -> list[tuple[float, float]]:
        return [px(cx - hx, cy + hy), px(cx + hx, cy - hy)]

    plan = Image.new("RGB", (size * scale, size * scale), (246, 246, 243))
    draw = ImageDraw.Draw(plan, "RGBA")
    draw.rectangle([px(ROOM_X[0], ROOM_Y[1]), px(ROOM_X[1], ROOM_Y[0])], fill=(255, 255, 255), outline=(60, 60, 60),
                   width=2 * scale)
    for rect in env.obstacles:
        draw.rectangle(box(*rect), fill=(176, 180, 188))
    draw.rectangle(box(*env.table_rect), fill=(196, 164, 124))
    start = px(*origin[:2])
    for point in hits[::12]:
        draw.line([start, px(*point[:2])], fill=(220, 40, 40, 40), width=scale)
    r = 1.6 * scale
    for point in hits:
        x, y = px(*point[:2])
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(215, 30, 30))
    x, y, yaw = env.base_pose()
    cx, cy = px(x, y)
    rr = ROBOT_RADIUS * ppm
    draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(40, 110, 220, 90), outline=(25, 70, 170), width=scale)
    draw.line([(cx, cy), px(x + 0.7 * math.cos(yaw), y + 0.7 * math.sin(yaw))], fill=(25, 70, 170), width=2 * scale)
    plan = np.asarray(plan.resize((size, size), Image.LANCZOS))
    left = captioned(plan, f"lidar scan, {int(hit.sum())} hits (red), robot (blue)")

    camera = DepthCamera(model, CHASSIS_DEPTH_CAMERA)
    rgb, depth = camera.render(data)
    range_max = CHASSIS_DEPTH_CAMERA.range_max
    h = (size - BAND) // 2
    w = h * 4 // 3
    right = np.concatenate([
        captioned(resize(rgb, w, h), "chassis camera, colour"),
        captioned(resize(_depth_colours(depth, range_max), w, h), f"depth, 0 (yellow) to {range_max:g} m (purple)"),
    ], axis=0)
    camera.close()
    env.close()
    save_png(MEDIA / "chassis_sensors.png", np.concatenate([left, right], axis=1))


# ------------------------------------------------------- deployment simulation
def deployment() -> None:
    images = {}
    for perturbation in (NOMINAL, COMBINED):
        sim = DeploySim(make_env("pick_place"), perturbation, seed=0)
        observation, _ = sim.reset(seed=PICK_SEED)
        images[perturbation.name] = observation.images["head"]
        sim.env.close()
    nominal, combined = images["nominal"], images["combined"]
    difference = np.abs(nominal.astype(np.int16) - combined.astype(np.int16))
    gain = 4
    panels = [
        captioned(nominal, "head camera, nominal"),
        captioned(combined, "head camera, 'combined' perturbation"),
        captioned(np.clip(gain * difference, 0, 255).astype(np.uint8), f"absolute difference x{gain}"),
    ]
    save_png(MEDIA / "deploy_perturbation.png", np.concatenate(panels, axis=1))


# ------------------------------------------------------------------------ hero
def hero() -> None:
    env, expert = nav_scene()
    for _ in range(2 * C.FPS):
        env.step(expert.act())
    view = FreeView(env.model, 960, 1280)
    x, y, _ = env.base_pose()
    view.look(((x + M.ROOM_CENTER[0]) / 2, (y + M.ROOM_CENTER[1]) / 2, 0.6), 6.8, HERO_AZIMUTH, -34)
    path = np.vstack([on_floor(expert.path[::3]), on_floor(env.goal[:2])])
    image = view.render(env.data, [(path, 0.025, PATH_RGBA)], [(on_floor(env.goal[:2], 0.01)[0], 0.16, GOAL_RGBA)])
    view.close()
    env.close()
    image = resize(image[120:840], 960, 540)
    Image.fromarray(image).quantize(256, method=Image.Quantize.MEDIANCUT).save(DOCS / "preview.png", optimize=True)
    report(DOCS / "preview.png")


JOBS = {"pick_place": pick_place, "navigation": navigation, "sensors": sensors, "deployment": deployment,
        "hero": hero}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(JOBS), default=list(JOBS))
    args = parser.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        JOBS[name]()


if __name__ == "__main__":
    main()
