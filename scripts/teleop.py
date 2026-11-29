"""Teleoperate the simulated H2-D with mouse and keyboard, to get a feel for the physics.

    uv run python scripts/teleop.py

Mouse (MuJoCo viewer):
  double-click the blue (left) or orange (right) sphere to select a hand target, then
  Ctrl + right-drag   move it          Ctrl + left-drag   rotate it
  left-drag / right-drag / scroll on empty space: orbit / pan / zoom the camera

Keys:
  Left arrow / Right arrow   close or open the left / right hand
  Up arrow                   new random scene        Down arrow   targets back on the hands
  Page Up / Page Down        roll the selected-side target   (side = last hand toggled)
  Space                      pause the physics
Other letter keys toggle MuJoCo visualisations (F: contact forces, C: contact points).
"""

from __future__ import annotations

import argparse
import math
import os
import time

# Policy-camera insets render offscreen with EGL; the viewer window uses its own GLFW context.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer

from h2d_skill import constants as C
from h2d_skill import model as M
from h2d_skill.env import H2DPickPlaceEnv
from h2d_skill.teleop import TeleopController

KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_SPACE = 266, 267, 32
INSET = (120, 160)  # camera inset height, width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cameras", action="store_true", help="do not show the policy cameras")
    parser.add_argument("--max-ticks", type=int, default=None, help="close after this many control periods (smoke test)")
    args = parser.parse_args()

    env = H2DPickPlaceEnv(image_size=INSET, teleop_targets=True)
    teleop = TeleopController(env)
    state = {"seed": args.seed, "paused": False, "side": "left", "pending": []}
    teleop.reset(seed=state["seed"])

    def on_key(key: int) -> None:  # runs on the viewer thread: only queue the request
        state["pending"].append(key)

    def handle(key: int) -> None:
        if key == KEY_LEFT:
            teleop.toggle_hand("left")
            state["side"] = "left"
        elif key == KEY_RIGHT:
            teleop.toggle_hand("right")
            state["side"] = "right"
        elif key == KEY_UP:
            state["seed"] += 1
            teleop.reset(seed=state["seed"])
        elif key == KEY_DOWN:
            teleop.targets_home()
        elif key in (KEY_PAGE_UP, KEY_PAGE_DOWN):
            teleop.rotate_target(state["side"], "x", math.radians(10 if key == KEY_PAGE_UP else -10))
        elif key == KEY_SPACE:
            state["paused"] = not state["paused"]

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=on_key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.opt.geomgroup[M.TELEOP_GROUP] = 1
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
        viewer.cam.lookat[:] = (0.4, 0.0, 1.0)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 160, -25
        period = 1.0 / C.FPS
        next_tick, tick, success = time.perf_counter(), 0, False
        last_time = env.data.time

        while viewer.is_running() and (args.max_ticks is None or tick < args.max_ticks):
            with viewer.lock():
                while state["pending"]:
                    handle(state["pending"].pop(0))
                if env.data.time < last_time:  # the viewer's own reset (Backspace)
                    teleop.reset(seed=state["seed"])
                if not state["paused"]:
                    success = teleop.tick()
                last_time = env.data.time

                lines = []
                for side in C.SIDES:
                    st = teleop.status(side)
                    lines.append(
                        f"{side:>5}: hand {st.closure:4.0%} closed, finger error {st.hand_error:.2f} rad,"
                        f" target {'reachable' if st.ik_error < 0.01 else f'OUT OF REACH by {st.ik_error * 100:.0f} cm'}"
                    )
                can_height = env.can_pos[2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)
                lines.append(f"  can: {can_height * 100:+.1f} cm above the table, grip force {env.can_contact_force():.1f} N")
                lines.append(f"scene seed {state['seed']}  {'PAUSED' if state['paused'] else ''}"
                             f"{'  SUCCESS' if success else ''}")
                text = "\n".join(lines)

                insets = []
                if not args.no_cameras and tick % 3 == 0:
                    h, w = INSET
                    for i, cam in enumerate(C.CAMERAS):
                        insets.append((mujoco.MjrRect(i * (w + 4), 0, w, h), env._render_camera(cam)))

            # The overlay calls wait for the viewer thread: never make them while holding its lock.
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, text, None))
            if insets:
                viewer.set_images(insets)
            viewer.sync()

            tick += 1
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()  # running slower than real time: do not try to catch up
    env.close()
    print(f"closed after {tick} control periods ({env.data.time:.1f} s simulated)")


if __name__ == "__main__":
    main()
