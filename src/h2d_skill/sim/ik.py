"""Damped least-squares inverse kinematics for one arm, on a scratch copy of the simulation state."""

from __future__ import annotations

import mujoco
import numpy as np

from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M


class ArmIK:
    def __init__(self, model: mujoco.MjModel, side: str, damping: float = 0.03, posture_gain: float = 0.05,
                 site: str | None = None):
        """`site`: the point of the hand to place (default `<side>_grasp`)."""
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site or f"{side}_grasp").id
        self.qadr = M.joint_qpos_addr(model, C.arm_joints(side))
        self.dadr = M.joint_dof_addr(model, C.arm_joints(side))
        self.range = np.array([model.jnt_range[model.joint(n).id] for n in C.arm_joints(side)])
        self.damping = damping
        self.posture_gain = posture_gain
        self.q_rest = np.zeros(7)

    def sync(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_kinematics(self.model, self.data)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site])
        return self.data.site_xpos[self.site].copy(), quat

    def solve(self, pos: np.ndarray, quat: np.ndarray, iters: int = 20) -> tuple[np.ndarray, float]:
        """Moves the scratch arm toward the pose; returns joint positions and position error (m)."""
        m, d = self.model, self.data
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        site_quat, quat_conj, err_quat = np.zeros(4), np.zeros(4), np.zeros(4)
        err = np.zeros(6)
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err[:3] = pos - d.site_xpos[self.site]
            mujoco.mju_mat2Quat(site_quat, d.site_xmat[self.site])
            mujoco.mju_negQuat(quat_conj, site_quat)
            mujoco.mju_mulQuat(err_quat, quat, quat_conj)
            mujoco.mju_quat2Vel(err[3:], err_quat, 1.0)
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            jjt = jac @ jac.T + self.damping**2 * np.eye(6)
            pinv = jac.T @ np.linalg.inv(jjt)
            q = d.qpos[self.qadr]
            dq = pinv @ err + (np.eye(7) - pinv @ jac) @ (self.posture_gain * (self.q_rest - q))
            d.qpos[self.qadr] = np.clip(q + dq, self.range[:, 0], self.range[:, 1])
        mujoco.mj_kinematics(m, d)
        return d.qpos[self.qadr].copy(), float(np.linalg.norm(pos - d.site_xpos[self.site]))
