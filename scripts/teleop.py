"""Teleoperate the simulated H2-D with keyboard and mouse, to get a feel for the physics.

    uv run python scripts/teleop.py

    uv run python scripts/teleop.py --task navigate

Insert cycles the active part: left arm, right arm, base (shown in the overlay).
Arm keys:
  arrows          move the target forward / back / left / right by 1 cm (robot frame)
  Page Up / Down  move it up / down by 1 cm
  Home / End      close / open the hand by a quarter
  F9 / F10        roll the wrist by 10 degrees
  F8              put the targets back on the hands
Base keys:
  up / down       forward speed +/- 0.1 m/s
  left / right    turn rate +/- 0.2 rad/s
  Home or End     stop
Always:
  Delete          new random scene
  Space           pause the physics

Mouse (MuJoCo viewer): double-click the blue (left) or orange (right) sphere, then
Ctrl + right-drag moves it in the view plane and Ctrl + left-drag rotates it.
Letter keys toggle MuJoCo visualisations (F: contact forces, C: contact points).
"""

from __future__ import annotations

import argparse
import os
import time

# Policy-camera insets render offscreen with EGL; the viewer window uses its own GLFW context.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer

from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.training.envs import TASKS, H2DNavigateEnv, make_env
from h2d_skill.training.teleop import KEY_HELP, KeyboardCommands, TeleopController

INSET = (120, 160)  # camera inset height, width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=list(TASKS), default="pick_place")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cameras", action="store_true", help="do not show the policy cameras")
    parser.add_argument("--max-ticks", type=int, default=None, help="close after this many control periods (smoke test)")
    args = parser.parse_args()

    env = make_env(args.task, image_size=INSET, teleop_targets=True)
    teleop = TeleopController(env)
    keys = KeyboardCommands(teleop, seed=args.seed)
    teleop.reset(seed=keys.seed)
    pending: list[int] = []

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=pending.append, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.opt.geomgroup[M.TELEOP_GROUP] = 1
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
        if isinstance(env, H2DNavigateEnv):  # follow the robot around the room
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.model.body("base_link").id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.0, 180, -35
        else:
            viewer.cam.lookat[:] = (0.4, 0.0, 1.0)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 160, -25
        period = 1.0 / C.FPS
        next_tick, tick, success = time.perf_counter(), 0, False
        last_time = env.data.time

        while viewer.is_running() and (args.max_ticks is None or tick < args.max_ticks):
            with viewer.lock():
                while pending:  # key presses arrive on the viewer thread: apply them here
                    keys.handle(pending.pop(0))
                if env.data.time < last_time:  # the viewer's own reset (Backspace)
                    teleop.reset(seed=keys.seed)
                if not keys.paused:
                    success = teleop.tick()
                last_time = env.data.time

                lines = []
                for side in C.SIDES:
                    st = teleop.status(side)
                    mark = ">" if side == keys.mode else " "
                    lines.append(
                        f"{mark}{side:>5}: hand {st.closure:4.0%} closed, finger error {st.hand_error:.2f} rad,"
                        f" target {'reachable' if st.ik_error < 0.01 else f'OUT OF REACH by {st.ik_error * 100:.0f} cm'}"
                    )
                command, measured = teleop.base_command, env.base_velocity()
                lines.append(
                    f"{'>' if keys.mode == 'base' else ' '} base: command {command[0]:+.1f} m/s {command[1]:+.1f} rad/s,"
                    f" actual {measured[0]:+.2f} m/s {measured[1]:+.2f} rad/s, collisions {env.robot_collisions()}"
                )
                if isinstance(env, H2DNavigateEnv):
                    distance, heading = env.goal_error()
                    lines.append(f"   goal: {distance:.2f} m away, heading off by {heading * 57.3:.0f} deg")
                can_height = env.can_pos[2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)
                lines.append(f"   can: {can_height * 100:+.1f} cm above the table, grip force {env.can_contact_force():.1f} N")
                lines.append(f"   scene seed {keys.seed}{'  PAUSED' if keys.paused else ''}{'  SUCCESS' if success else ''}")
                text = "\n".join(lines)

                insets = []
                if not args.no_cameras and tick % 3 == 0:
                    h, w = INSET
                    for i, cam in enumerate(C.CAMERAS):
                        insets.append((mujoco.MjrRect(i * (w + 4), 0, w, h), env._render_camera(cam)))

            # The overlay calls wait for the viewer thread: never make them while holding its lock.
            viewer.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, text, None),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, KEY_HELP, None),
            ])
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
