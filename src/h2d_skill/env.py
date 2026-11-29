"""Gymnasium environment: fixed-base H2-D with Dex3 hands, pick the red can and place it on the green target."""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from h2d_skill import constants as C
from h2d_skill import model as M
from h2d_skill.ik import ArmIK

N_SUBSTEPS = round(1.0 / (C.FPS * M.TIMESTEP))
# Grasp-point position of the retracted "home" pose (y mirrored for the right arm).
HOME_GRASP_POS = (0.28, 0.20, 1.12)
# Can spawn area for the left arm (mirrored in y for the right arm), in world coordinates.
CAN_X = (0.40, 0.48)
CAN_Y = (0.16, 0.30)
TARGET_X = (0.40, 0.46)
TARGET_Y = (-0.04, 0.04)
SUCCESS_RADIUS = 0.04


class H2DPickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": C.FPS}

    def __init__(
        self,
        image_size: tuple[int, int] = (240, 320),
        sides: tuple[str, ...] = C.SIDES,
        max_episode_steps: int = 400,
        render_mode: str = "rgb_array",
        teleop_targets: bool = False,
    ):
        self.model = M.build_model(teleop_targets)
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.sides = tuple(sides)
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.task = C.TASK
        self._renderer: mujoco.Renderer | None = None
        self._steps = 0
        self.side = self.sides[0]

        m = self.model
        self._qpos = M.joint_qpos_addr(m, C.STATE_NAMES)
        self._act = M.actuator_ids(m, C.STATE_NAMES)
        self._held_act = M.actuator_ids(m, list(C.HELD_JOINTS))
        self._held_qpos = M.joint_qpos_addr(m, list(C.HELD_JOINTS))
        self._held_target = np.array(list(C.HELD_JOINTS.values()))
        self._can_qpos = m.joint("can_free").qposadr[0]
        self._can_body = m.body("can").id
        self._can_geom = m.geom("can").id
        self._target_mocap = m.body("target").mocapid[0]
        self._hand_geoms = {
            g for g in range(m.ngeom) if "_hand_" in m.body(m.geom_bodyid[g]).name and m.geom_conaffinity[g]
        }

        home = np.zeros(C.ACTION_DIM)
        for side in C.SIDES:
            ik = ArmIK(m, side)
            _, quat = ik.pose()
            x, y, z = HOME_GRASP_POS
            home[C.ARM_SLICE[side]], err = ik.solve(np.array([x, y if side == "left" else -y, z]), quat, iters=300)
            if err > 1e-3:
                raise RuntimeError(f"home pose unreachable for the {side} arm (error {err:.4f} m)")
            home[C.HAND_SLICE[side]] = C.HAND_OPEN[side]
        self._home = home.astype(np.float32)

        limits = np.array([m.jnt_range[m.joint(n).id] for n in C.STATE_NAMES], dtype=np.float32)
        self.action_space = gym.spaces.Box(limits[:, 0], limits[:, 1], dtype=np.float32)
        h, w = image_size
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-np.inf, np.inf, (C.ACTION_DIM,), np.float32),
                "pixels": gym.spaces.Dict(
                    {cam: gym.spaces.Box(0, 255, (h, w, 3), np.uint8) for cam in C.CAMERAS}
                ),
            }
        )

    # ------------------------------------------------------------------ state
    def state(self) -> np.ndarray:
        return self.data.qpos[self._qpos].astype(np.float32)

    @property
    def can_pos(self) -> np.ndarray:
        return self.data.xpos[self._can_body].copy()

    @property
    def target_pos(self) -> np.ndarray:
        return self.data.mocap_pos[self._target_mocap].copy()

    def can_contact_force(self) -> float:
        """Total normal force (N) that the robot exerts on the can."""
        force, total = np.zeros(6), 0.0
        for i, con in enumerate(self.data.contact[: self.data.ncon]):
            if self._can_geom in (con.geom1, con.geom2):
                other = con.geom2 if con.geom1 == self._can_geom else con.geom1
                if self.model.geom_bodyid[other] != 0 and self.model.body(self.model.geom_bodyid[other]).name != "can":
                    mujoco.mj_contactForce(self.model, self.data, i, force)
                    total += force[0]
        return total

    def _can_touches_hand(self) -> bool:
        for con in self.data.contact[: self.data.ncon]:
            pair = {con.geom1, con.geom2}
            if self._can_geom in pair and pair & self._hand_geoms:
                return True
        return False

    def is_success(self) -> bool:
        can = self.can_pos
        on_target = np.linalg.norm(can[:2] - self.target_pos[:2]) < SUCCESS_RADIUS
        resting = abs(can[2] - (M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)) < 0.01
        upright = self.data.xmat[self._can_body].reshape(3, 3)[2, 2] > 0.95
        return bool(on_target and resting and upright and not self._can_touches_hand())

    def _render_camera(self, camera: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self.image_size)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def _obs(self) -> dict:
        return {
            "agent_pos": self.state(),
            "pixels": {cam: self._render_camera(cam) for cam in C.CAMERAS},
        }

    # -------------------------------------------------------------------- api
    def _apply_action(self, action: np.ndarray) -> None:
        self.data.ctrl[self._act] = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[self._held_act] = self._held_target

    def home_action(self) -> np.ndarray:
        return self._home.copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)
        d = self.data

        self.side = options.get("side") or self.sides[rng.integers(len(self.sides))]
        sign = 1.0 if self.side == "left" else -1.0
        can_xy = options.get("can_xy")
        if can_xy is None:
            can_xy = (rng.uniform(*CAN_X), sign * rng.uniform(*CAN_Y))
        target_xy = options.get("target_xy")
        if target_xy is None:
            target_xy = (rng.uniform(*TARGET_X), rng.uniform(*TARGET_Y))

        d.qpos[self._held_qpos] = self._held_target
        d.qpos[self._qpos] = self._home
        d.qpos[self._can_qpos : self._can_qpos + 3] = (*can_xy, M.TABLE_TOP_Z + M.CAN_HALF_HEIGHT)
        d.qpos[self._can_qpos + 3 : self._can_qpos + 7] = (1, 0, 0, 0)
        d.mocap_pos[self._target_mocap] = (*target_xy, M.TABLE_TOP_Z + 0.001)

        self._apply_action(self._home)
        mujoco.mj_step(self.model, d, 5 * N_SUBSTEPS)  # let the scene settle
        self._steps = 0
        return self._obs(), {"is_success": False, "side": self.side}

    def simulate(self, action) -> bool:
        """Applies one action for one control period, without rendering; returns success."""
        self._apply_action(np.asarray(action, dtype=np.float64))
        mujoco.mj_step(self.model, self.data, N_SUBSTEPS)
        self._steps += 1
        return self.is_success()

    def step(self, action):
        success = self.simulate(action)
        truncated = self._steps >= self.max_episode_steps
        return self._obs(), float(success), success, truncated, {"is_success": success}

    def render(self):
        return self._render_camera("head")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
