"""MuJoCo side of grasp_control: low-level motor commands in, measured state out.

The commanded motors get their command like real ones: position actuator with the command's
kp / kd (written to the model when they change), position target q, feed-forward torque tau
(as a generalized force on the joint). Gravity acts on the arms and hands: their `gravcomp`
is switched off, the controller compensates it.
"""

from __future__ import annotations

import mujoco
import numpy as np

from h2d_skill.sim.grasp_control import MotorCmd, Observation, finger_of


class MujocoRobot:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, config: dict, target_body: str,
                 others: tuple[str, ...] = ()):
        """`others`: bodies that neither the hand nor the object may touch (the other tubes):
        every such contact is recorded in `collisions` (pair -> largest normal force, N)."""
        self.m, self.d = m, d
        self.others = {m.body(n).id for n in others}
        self.collisions: dict[str, float] = {}
        self.collision_t: dict[str, float] = {}  # first time of each
        side, other = config["side"], ("left" if config["side"] == "right" else "right")
        roots = {m.body(f"{s}_shoulder_pitch_link").id for s in (side, other)}
        for b in range(m.nbody):
            a = b
            while a and a not in roots:
                a = m.body_parentid[a]
            if a in roots:
                m.body_gravcomp[b] = 0.0
        for name, value in config["held"].items():
            d.ctrl[m.actuator(name).id] = value
        self.joints = config["arm"] + config["other_arm"] + config["hand_driven"]
        self.act = {n: m.actuator(n).id for n in self.joints}
        self.dof = {n: m.joint(n).dofadr[0] for n in self.joints}
        self.qadr = {n: m.joint(n).qposadr[0] for n in self.joints}
        self.limit = {n: (m.jnt_actfrcrange[m.joint(n).id][1] if m.jnt_actfrclimited[m.joint(n).id] else np.inf)
                      for n in self.joints}
        self.obj = m.joint(f"{target_body}_free").qposadr[0]
        self.target = m.body(target_body).id
        hand_prefix = f"{side}_hand_"
        self.finger = {b: finger_of(m.body(b).name) for b in range(m.nbody) if m.body(b).name.startswith(hand_prefix)}
        self._force = np.zeros(6)
        self._touch: dict[int, float] = {}
        self._samples = 0

    def step(self, substeps: int) -> None:
        """Physics steps of one control period, summing the hand-object contact forces."""
        m, d = self.m, self.d
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            self._samples += 1
            for i, c in enumerate(d.contact[:d.ncon]):
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if self.others and (b1 in self.others) != (b2 in self.others):
                    mover = b2 if b1 in self.others else b1
                    if mover == self.target or mover in self.finger:
                        mujoco.mj_contactForce(m, d, i, self._force)
                        key = f"{m.body(mover).name}/{m.body(b1 if b1 in self.others else b2).name}"
                        self.collisions[key] = max(self.collisions.get(key, 0.0), abs(float(self._force[0])))
                        self.collision_t.setdefault(key, round(float(d.time), 3))
                hand = b1 if b2 == self.target else b2 if b1 == self.target else None
                if hand in self.finger:
                    mujoco.mj_contactForce(m, d, i, self._force)
                    f = self.finger[hand]
                    self._touch[f] = self._touch.get(f, 0.0) + abs(float(self._force[0]))

    def observe(self) -> Observation:
        """State now; tactile force per finger as the mean over the period since the last call."""
        d = self.d
        touch = {f: v / max(self._samples, 1) for f, v in self._touch.items()}
        self._touch, self._samples = {}, 0
        return Observation(q={n: float(d.qpos[a]) for n, a in self.qadr.items()},
                           object_pose=d.qpos[self.obj:self.obj + 7].copy(), touch=touch)

    def apply(self, cmd: dict[str, MotorCmd]) -> None:
        m, d = self.m, self.d
        for n, c in cmd.items():
            a = self.act[n]
            if m.actuator_gainprm[a, 0] != c.kp or m.actuator_biasprm[a, 2] != -c.kd:
                m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = c.kp, -c.kp, -c.kd
            d.ctrl[a] = c.q
            d.qfrc_applied[self.dof[n]] = float(np.clip(c.tau, -self.limit[n], self.limit[n]))
