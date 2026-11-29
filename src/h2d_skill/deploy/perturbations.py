"""Differences between the training simulation and the deployment simulation.

A policy that only works on the physics it was trained on has learnt the simulator. Each
perturbation changes one thing that will differ on the real robot; the values are ranges
chosen for this prototype, not measured tolerances of the H2-D.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.sim.base import G1D_ANGULAR, G1D_LINEAR, BaseResponse
from h2d_skill.training.envs import H2DEnv


@dataclass(frozen=True)
class Perturbation:
    name: str = "nominal"
    friction_scale: float = 1.0  # contact friction of every geom
    arm_gain_scale: float = 1.0  # kp and kd of the arm servos
    hand_gain_scale: float = 1.0  # kp and kd of the finger servos
    joint_friction_scale: float = 1.0  # friction loss of every joint
    can_mass_scale: float = 1.0
    light_scale: float = 1.0  # brightness of the scene lights
    camera_shift: float = 0.0  # m, 1 sigma displacement of each camera
    base_delay_scale: float = 1.0  # dead time of the base
    base_accel_scale: float = 1.0  # acceleration and deceleration of the base
    image_noise: float = 0.0  # 1 sigma, on 0-255 pixel values
    state_noise: float = 0.0  # 1 sigma, rad on joints and m/s, rad/s on the base
    observation_latency: int = 0  # control periods between measurement and policy
    action_latency: int = 0  # control periods between policy output and actuation

    def apply(self, env: H2DEnv, rng: np.random.Generator) -> None:
        """Changes the model of `env` in place. Use a fresh environment per perturbation."""
        m = env.model
        m.geom_friction[:, 0] *= self.friction_scale
        for ids, scale in ((env._act[:14], self.arm_gain_scale), (env._act[14:], self.hand_gain_scale)):
            m.actuator_gainprm[ids, 0] *= scale
            m.actuator_biasprm[ids, 1] *= scale
            m.actuator_biasprm[ids, 2] *= scale
        m.dof_frictionloss[:] *= self.joint_friction_scale
        m.body_mass[env._can_body] *= self.can_mass_scale
        m.body_inertia[env._can_body] *= self.can_mass_scale
        m.light_diffuse[:] = np.clip(m.light_diffuse * self.light_scale, 0.0, 1.0)
        m.vis.headlight.ambient[:] = np.clip(m.vis.headlight.ambient * self.light_scale, 0.0, 1.0)
        if self.camera_shift:
            for cam in C.CAMERAS:
                m.cam_pos[m.camera(cam).id] += rng.normal(0.0, self.camera_shift, 3)
        # Masses and gains feed constants that MuJoCo precomputes: without this the solver works
        # on stale values and the simulation diverges.
        mujoco.mj_setConst(m, env.data)
        env.base_response = BaseResponse(
            1.0 / C.FPS,
            linear=replace(G1D_LINEAR, delay=G1D_LINEAR.delay * self.base_delay_scale,
                           accel=G1D_LINEAR.accel * self.base_accel_scale,
                           decel=G1D_LINEAR.decel * self.base_accel_scale),
            angular=replace(G1D_ANGULAR, delay=G1D_ANGULAR.delay * self.base_delay_scale,
                            accel=G1D_ANGULAR.accel * self.base_accel_scale,
                            decel=G1D_ANGULAR.decel * self.base_accel_scale),
        )


NOMINAL = Perturbation()

# One factor at a time, then all the mild ones together.
SINGLE = (
    Perturbation("friction_low", friction_scale=0.6),
    Perturbation("friction_high", friction_scale=1.4),
    Perturbation("gains_low", arm_gain_scale=0.7, hand_gain_scale=0.7),
    Perturbation("gains_high", arm_gain_scale=1.3, hand_gain_scale=1.3),
    Perturbation("joint_friction_x3", joint_friction_scale=3.0),
    Perturbation("can_heavy", can_mass_scale=2.5),
    Perturbation("light_dim", light_scale=0.5),
    Perturbation("camera_shift_1cm", camera_shift=0.01),
    Perturbation("sensor_noise", image_noise=8.0, state_noise=0.01),
    Perturbation("latency_130ms", observation_latency=2, action_latency=2),
    Perturbation("base_sluggish", base_delay_scale=1.5, base_accel_scale=0.7),
)
COMBINED = Perturbation(
    "combined", friction_scale=0.8, arm_gain_scale=0.85, hand_gain_scale=0.85, joint_friction_scale=2.0,
    can_mass_scale=1.5, light_scale=0.75, camera_shift=0.005, image_noise=5.0, state_noise=0.005,
    observation_latency=1, action_latency=1, base_delay_scale=1.25, base_accel_scale=0.85,
)
ALL = {p.name: p for p in (NOMINAL, *SINGLE, COMBINED)}
