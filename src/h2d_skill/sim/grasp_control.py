"""Closed-loop grasp controller, the same in MuJoCo and in Isaac Sim.

Modelled on how Unitree drives the robot (unitree_sim_isaaclab, xr_teleoperate): every control
period the controller reads the robot state and sends one low-level command per motor, as on
`rt/lowcmd`: position target `q`, velocity target `dq`, gains `kp` / `kd` and a feed-forward
torque `tau`. The motor applies tau + kp (q - q_meas) + kd (dq - dq_meas), within its torque
limit. Gravity is real in the simulation and the controller compensates it with `tau`,
computed from its own model of the robot (kinematics.py, the URDF), as xr_teleoperate does.

What is closed-loop:
- the arm: inverse kinematics from the measured joint positions, toward a grasp point placed
  on the object's measured pose (here the simulator's pose stands in for perception); before
  the hand closes, the measured grasp point must be within `ALIGN_TOL` of the object, with an
  integral correction of the remaining error; if the hand touches the object on the way in,
  it stops there and closes;
- the hand: each finger closes until its tactile force passes `TOUCH_N`, then closes a little
  further so that it presses with about `GRIP_TORQUE` (kp x the extra angle), whatever the
  object's size; a finger that reaches the closed posture without touching counts as missed.
  If two fingers do not touch, with the thumb or the palm on the other side, the hand opens
  and the grasp starts again from the object's new pose (`MAX_ATTEMPTS`);
- the lift: if the object stays `DROP` behind the rising hand, it slipped out: same retry;
- placing a tube in a rack hole (`place`): the hand carries the tube over the hole and moves
  so that the tube's measured bottom is over the hole's centre (integral alignment, within
  `HOLE_TOL`) and turns so that the tube's measured axis is vertical (within `TILT_TOL`),
  then goes down slowly while still correcting both; if the hand goes down `STUCK`
  more than the tube, the tube is caught on the plate: back up, align, try again. It lets go
  once the tube's bottom is past `release_z` (in the second plate) and backs away.

numpy only: runs in Isaac Sim's Python too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from kinematics import UrdfModel, axis_angle, quat_matrix, rotation_error  # Isaac Sim: this folder on sys.path
except ImportError:
    from h2d_skill.sim.kinematics import UrdfModel, axis_angle, quat_matrix, rotation_error

CONTROL_DT = 1.0 / 30.0
TOUCH_N = 0.2  # [N] a finger touches (the Dex5-1P sensor threshold is 10 g = 0.098 N)
GRIP_TORQUE = 0.4  # [Nm] finger joint torque once in contact (motor limit 0.93 Nm)
CLOSE_TIME = 0.8  # [s] open -> closed posture, if nothing is touched (1.5 s let the tube slip more in Isaac)
ALIGN_TOL = 0.003  # [m] measured grasp point to its goal, before closing
ALIGN_TIMEOUT = 1.5  # [s]
SPEED = 0.25  # [m/s] of the grasp point's reference, far from the object
SPEED_NEAR = 0.08  # [m/s] last approach and lift
LIFT = 0.10  # [m]
HOLD_TIME = 1.0  # [s]
# Placing a tube in a rack hole (`place`):
CLEAR = 0.008  # [m] tube bottom above the rack's top plate before going in
HOLE_TOL = 0.0003  # [m] tube bottom to hole centre, horizontally, before going in
HOLE_GAIN = 0.3  # integral gain of that alignment, per control period
TILT_TOL = np.radians(0.5)  # tube axis to vertical, before going in (0.5 mm play in a 14 mm hole)
TILT_GAIN = 0.3  # integral gain of the hand's rotation that keeps the tube vertical
INSERT_SPEED = 0.015  # [m/s]
STUCK = 0.004  # [m] hand gone down this much more than the tube: the tube is caught on the plate
BACK_UP = 0.006  # [m]
MAX_INSERTS = 4
ENTERED = 0.003  # [m] tube bottom below the top plate's top: it is in the hole
RETREAT = 0.06  # [m] hand back along the approach direction, then up, after letting go
MAX_ATTEMPTS = 2
DROP = 0.02  # [m] object behind the hand while lifting: it slipped out
UNSTICK = 0.05  # [m] of the lift with the object kept upright, where it stood before closing
UNSTICK_SPEED = 0.03  # [m/s]
LOST_TICKS = 5  # control periods with no gripping finger touching while holding: the object is lost
PINCH_HOLE_TOL = 0.0008  # [m] HOLE_TOL held from above: the hanging tube swings more than 0.3 mm, and once
# its bottom is in the hole the hand turns it upright (_insert)
HOLD_N = 1.5  # [N] a gripping finger (`grip`) pressing less than this closes further, while holding
REGRIP_RATE = 0.05  # [closure / s] of that
TURN_SPEED = np.radians(60)  # [rad/s] of the hand toward `hand_rot`, on the way to the object
FINGERS = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "little"}


def finger_of(name: str) -> int:
    """Finger of a Dex5 joint or link ('right_hand_Pitch_22R' -> 2; the palm, base_link00 -> 0)."""
    tag = name.rsplit("_", 1)[-1]
    return int(tag[0]) if tag[0].isdigit() and not name.endswith("link00") else 0


@dataclass
class MotorCmd:
    q: float
    dq: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    tau: float = 0.0


@dataclass
class Observation:
    q: dict[str, float]  # measured joint positions
    object_pose: np.ndarray  # x y z qw qx qy qz of the object to pick
    # normal force per finger (0 = palm), N, mean over the last control period
    touch: dict[int, float] = field(default_factory=dict)


class GraspController:
    def __init__(self, urdf: str, config: dict, grasp_offset=(0.0, 0.0, 0.0), approach=(0.0, -0.12, 0.0),
                 place: dict | None = None, in_hole: bool = False, lift: float = LIFT):
        """`config`: see model.lowcmd_config. `grasp_offset`: grasp point from the object's
        origin, world frame. `approach`: the hand comes from this side of the object.
        `place`: after lifting it, put the object (a tube: origin at its bottom) into a rack
        hole: {"hole": [x, y] of its centre, "top_z": top of the rack's top plate,
        "release_z": tube bottom height at which to let go} (world frame). `in_hole`: the
        object stands in a rack hole: pulled out slowly, upright and centred (UNSTICK).
        `lift`: how high the object goes before being carried.
        With `hand_rot` in `config` the hand turns to that orientation on its way to the object
        (the pinch, from above); with `grip`, those fingers must all touch to hold it."""
        self.place, self.in_hole, self.lift = place, in_hole, lift
        self.hand_rot = np.array(config["hand_rot"]) if config.get("hand_rot") else None
        self.grip = config.get("grip")
        self.lost, self.give_up = 0, False
        # Held from above between two fingertips, a tube hangs from them like a pendulum: it
        # is kept vertical by gravity, not by turning the hand, and it is moved by moving the
        # pinch point, more gently (`hole_gain`).
        self.from_above = self.hand_rot is not None
        self.hole_gain = HOLE_GAIN / 3 if self.from_above else HOLE_GAIN
        # where the arm cannot hold both (the turned pinch high above the rack), keep the
        # position: the hanging tube follows the pinch point, not the hand's turn
        self.rot_weight = 0.3 if self.from_above else 1.0
        self.pinch_axis = np.array(config.get("pinch_axis", (0.0, 0.0, 0.0)))
        self.kin = UrdfModel(urdf)
        self.cfg = config
        self.arm, self.other_arm = config["arm"], config["other_arm"]
        self.hand = config["hand_driven"]
        self.site_link, self.site_point = config["site_link"], np.array(config["site_point"])
        self.grasp_offset, self.approach = np.array(grasp_offset), np.array(approach)
        self.open = config["open"]
        self.closed = config["closed"]
        self.fingers = {f: [j for j in self.hand if finger_of(j) == f] for f in FINGERS}
        kp = config["hand_gains"][0]
        # closure fraction beyond first contact that gives GRIP_TORQUE on the joint moving most
        # (a finger that does not move between the two postures: no squeeze, it is never touched)
        grip_torque = config.get("grip_torque", GRIP_TORQUE)
        self.squeeze = {f: grip_torque / kp / max(max(abs(self.closed[j] - self.open[j]) for j in js), 1e-6)
                        for f, js in self.fingers.items()}
        self.log: list[dict] = []
        self.phase = "start"

    # --- helpers -------------------------------------------------------------------------
    def site(self, q: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        pose = self.kin.fk(q)[self.site_link]
        return pose[:3, :3] @ self.site_point + pose[:3, 3], pose[:3, :3]

    def ik(self, q_start: dict[str, float], pos: np.ndarray, iters: int = 10) -> dict[str, float]:
        """Damped least squares toward (pos, start orientation), from `q_start`."""
        q = dict(q_start)
        lo = np.array([self.kin.joints[n].limit[0] for n in self.arm])
        hi = np.array([self.kin.joints[n].limit[1] for n in self.arm])
        for _ in range(iters):
            p, rot = self.site(q)
            w = self.rot_weight
            err = np.concatenate([pos - p, w * rotation_error(self.rot, rot)])
            jac = self.kin.jacobian(q, self.site_link, self.site_point, self.arm) * np.repeat([1.0, w], 3)[:, None]
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 0.03**2 * np.eye(6))
            qa = np.array([q[n] for n in self.arm])
            step = pinv @ err + (np.eye(7) - pinv @ jac) @ (0.05 * (0.0 - qa))
            for n, v in zip(self.arm, np.clip(qa + step, lo, hi)):
                q[n] = float(v)
        return q

    def _waypoints(self, obj: np.ndarray) -> list[tuple[np.ndarray, float]]:
        grasp = obj[:3] + self.grasp_offset
        points = [(np.array([0.28, -0.20, 1.12]), SPEED), (grasp + self.approach + [0, 0, 0.05], SPEED),
                  (grasp + self.approach, SPEED_NEAR), (grasp, SPEED_NEAR)]
        if self.from_above:  # the last centimetre slowly: the arm overshot by 4 mm in Isaac and the thumb hit a tube
            points[-1:] = [(grasp + [0, 0, 0.01], SPEED_NEAR), (grasp, SPEED_NEAR / 4)]
        return points

    # --- control ---------------------------------------------------------------------------
    def step(self, obs: Observation) -> dict[str, MotorCmd]:
        q = obs.q
        if self.phase == "start":
            self.t = 0.0
            self.q_cmd = {n: q[n] for n in self.arm}
            self.q_hold = {n: q[n] for n in self.other_arm}
            self.ref, self.rot = self.site(q)
            self.attempt = 1
            self._approach(obs)
        self.t += CONTROL_DT
        site, rot = self.site(q)
        getattr(self, "_" + self.phase)(obs, site)
        if self.grip and self.phase in ("lift", "hold", "carry", "align_hole", "insert"):
            # grip force control: a fingertip pinch loosens as the object turns in it
            for f in self.grip:
                if obs.touch.get(f, 0.0) < HOLD_N:
                    self.closure[f] = min(1.0, self.closure[f] + REGRIP_RATE * CONTROL_DT)
            # lost: stop chasing it (its pose no longer tells where the hand is), go up, give up
            untouched = all(obs.touch.get(f, 0.0) < TOUCH_N for f in self.grip)
            self.lost = self.lost + 1 if untouched else 0
            if self.lost >= LOST_TICKS:
                in_hole = (self.place and self.phase in ("insert", "align_hole")
                           and self._bottom(obs)[2] < self.place["top_z"] - ENTERED)
                # slipped out with its bottom already in the hole: the hole guides it down, as a release
                self.phase, self.retreat_from, self.give_up = "retreat", self.ref.copy(), not in_hole

        # Arm: IK of the reference (+ integral correction) from the measured joints.
        target = self.ref + self.correction
        q_ik = self.ik({**q, **self.q_cmd}, target)
        self.q_cmd = {n: q_ik[n] for n in self.arm}
        gravity = self.kin.gravity(q, self.arm + self.other_arm + self.hand)
        cmd = {}
        for n in self.arm:
            kp, kd = self.cfg["arm_gains"][n]
            cmd[n] = MotorCmd(self.q_cmd[n], kp=kp, kd=kd, tau=gravity[n])
        for n in self.other_arm:
            kp, kd = self.cfg["arm_gains"][n]
            cmd[n] = MotorCmd(self.q_hold[n], kp=kp, kd=kd, tau=gravity[n])
        kp, kd = self.cfg["hand_gains"]
        for f, js in self.fingers.items():
            c = self.closure[f]
            for n in js:
                cmd[n] = MotorCmd(self.open[n] + c * (self.closed[n] - self.open[n]), kp=kp, kd=kd, tau=gravity[n])
        self.log.append({"t": round(self.t, 4), "phase": self.phase, "attempt": self.attempt,
                         "site_error_mm": round(1000 * float(np.linalg.norm(site - self.ref)), 2),
                         "site": [round(float(v), 5) for v in site],
                         "rot_error_deg": round(float(np.degrees(np.linalg.norm(rotation_error(self.rot, rot)))), 1),
                         "touch": {FINGERS.get(f, "palm"): round(v, 3) for f, v in obs.touch.items()},
                         "closure": {FINGERS[f]: round(c, 3) for f, c in self.closure.items()}})
        return cmd

    def _move(self, goal: np.ndarray, speed: float) -> bool:
        """Moves the reference toward `goal`; True once there."""
        delta = goal - self.ref
        dist = float(np.linalg.norm(delta))
        if dist <= speed * CONTROL_DT:
            self.ref = goal.copy()
            return True
        self.ref = self.ref + delta / dist * speed * CONTROL_DT
        return False

    def _approach(self, obs: Observation, site=None) -> None:
        if self.phase != "approach":
            self.phase, self.waypoint = "approach", 0
            self.closure = dict.fromkeys(FINGERS, 0.0)
            self.correction = np.zeros(3)
            return
        # The waypoints follow the object's measured pose every period.
        if self.waypoint == len(self._waypoints(obs.object_pose)) - 1 and self._touching(obs):
            self._start_closing(obs)
            return
        if self.hand_rot is not None and not self._turn() and self.waypoint >= 2:
            return  # not over the object before the hand has turned
        goal, speed = self._waypoints(obs.object_pose)[self.waypoint]
        if self._move(goal, speed):
            self.waypoint += 1
            if self.waypoint == len(self._waypoints(obs.object_pose)):
                self.phase, self.t_phase = "align", self.t

    def _turn(self) -> bool:
        """Turns the orientation reference toward `hand_rot`; True once there."""
        err = rotation_error(self.hand_rot, self.rot)
        angle = float(np.linalg.norm(err))
        if angle < 1e-4:
            return True
        self.rot = axis_angle(err / angle, min(angle, TURN_SPEED * CONTROL_DT)) @ self.rot
        return False

    def _touching(self, obs: Observation) -> bool:
        return any(v > TOUCH_N for v in obs.touch.values())

    def _start_closing(self, obs: Observation | None = None) -> None:
        self.phase, self.t_phase = "close", self.t
        if obs is not None:
            self.start_xy = np.asarray(obs.object_pose[:2], dtype=float).copy()
            self.start_cap = self._held_point(obs)[:2].copy()
        self.contact_at: dict[int, float] = {}

    def _align(self, obs: Observation, site: np.ndarray) -> None:
        # Hand already on the object: close where it is (pushing on toward the object's
        # moving pose would push it away, or over).
        if self._touching(obs):
            self._start_closing(obs)
            return
        goal, _ = self._waypoints(obs.object_pose)[-1]
        self._move(goal, SPEED_NEAR)
        error = self.ref - site
        if np.linalg.norm(error) < ALIGN_TOL or self.t - self.t_phase > ALIGN_TIMEOUT:
            self._start_closing(obs)
            return
        self.correction = np.clip(self.correction + 0.3 * error, -0.01, 0.01)

    def _close(self, obs: Observation, site: np.ndarray) -> None:
        if self.in_hole and self.from_above:
            # Fingertips landing one before the other push the cap aside, the tube tilting in
            # its hole: the hand follows the cap, so that it stays where it stood.
            self.ref[:2] += HOLE_GAIN * (self.start_cap - self._held_point(obs)[:2])
        if self.in_hole and not self.from_above:
            # The closing fingers pull the object to where they hold it in the hand; held by
            # its hole, it is pushed against the hole's wall instead. The hand moves so that
            # the object stays where it stood: the hand comes to the object.
            self.ref[:2] += HOLE_GAIN * (self.start_xy - np.asarray(obs.object_pose[:2], dtype=float))
        rate = CONTROL_DT / CLOSE_TIME
        for f in FINGERS:
            if f not in self.contact_at and obs.touch.get(f, 0.0) > TOUCH_N:
                self.contact_at[f] = self.closure[f]
            stop = min(1.0, self.contact_at[f] + self.squeeze[f]) if f in self.contact_at else 1.0
            self.closure[f] = min(stop, self.closure[f] + rate)
        settled = all(self.closure[f] >= (min(1.0, self.contact_at[f] + self.squeeze[f]) if f in self.contact_at else 1.0)
                      for f in FINGERS)
        if not settled:
            self.t_phase = self.t
            return
        if self.t - self.t_phase < 0.2:  # let the fingers reach their targets
            return
        fingers = [f for f in FINGERS if f != 1 and f in self.contact_at]
        opposed = 1 in self.contact_at or obs.touch.get(0, 0.0) > TOUCH_N  # thumb or palm
        held = all(f in self.contact_at for f in self.grip) if self.grip else opposed and len(fingers) >= 2
        if held:
            self.grasped_at = self.ref.copy()
            self.object_at = obs.object_pose[:3].copy()
            self.phase = "lift"
        elif self.attempt < MAX_ATTEMPTS:
            self.attempt += 1
            self.phase = "reopen"
        else:
            self.phase = "failed"

    def _reopen(self, obs: Observation, site: np.ndarray) -> None:
        rate = CONTROL_DT / CLOSE_TIME
        for f in FINGERS:
            self.closure[f] = max(0.0, self.closure[f] - rate)
        if all(c == 0.0 for c in self.closure.values()):
            self.phase, self.waypoint = "approach", 1  # back above and beside the object, then in again
            self.correction = np.zeros(3)

    def _dropped(self, obs: Observation) -> bool:
        """The object stays behind the rising hand: open and try again (or give up)."""
        behind = (self.ref[2] - self.grasped_at[2]) - (obs.object_pose[2] - self.object_at[2])
        if behind < DROP:
            return False
        self.drops = getattr(self, "drops", 0) + 1
        if self.attempt < MAX_ATTEMPTS:
            self.attempt += 1
            self.phase = "reopen"
        else:
            self.phase = "failed"
        return True

    def _lift(self, obs: Observation, site: np.ndarray) -> None:
        if self._dropped(obs):
            return
        # First centimetres, slowly: keep the object upright and where it stood before the hand
        # closed. Pulled out of a rack hole tilted or pushed sideways, a tube jams between the
        # two plates.
        speed = SPEED_NEAR
        if self.in_hole and obs.object_pose[2] - self.object_at[2] < UNSTICK:
            if not self.from_above:
                self.ref[:2] += HOLE_GAIN * (self.start_xy - np.asarray(obs.object_pose[:2], dtype=float))
                self._straighten(obs, TILT_GAIN)
            speed = UNSTICK_SPEED
        if self._move(np.array([self.ref[0], self.ref[1], self.grasped_at[2] + self.lift]), speed):
            self.phase, self.t_phase = "hold", self.t

    def _hold(self, obs: Observation, site: np.ndarray) -> None:
        if self._dropped(obs):
            return
        if self.t - self.t_phase >= HOLD_TIME:
            self.phase = "carry" if self.place else "done"
            self.inserts = 0

    # --- placing in a rack hole: everything on the measured position of the tube's bottom ---
    def _bottom(self, obs: Observation) -> np.ndarray:
        return np.asarray(obs.object_pose[:3], dtype=float)

    def _held_point(self, obs: Observation) -> np.ndarray:
        """Where on the object the hand holds it (the grasp point), from its measured pose
        (`grasp_offset` is in the world frame of the object standing upright, unturned)."""
        return np.asarray(obs.object_pose[:3], dtype=float) + quat_matrix(obs.object_pose[3:7]) @ self.grasp_offset

    def _tilt(self, obs: Observation) -> np.ndarray:
        """Rotation vector from the tube's axis to vertical."""
        axis = quat_matrix(obs.object_pose[3:7])[:, 2]
        return np.cross(axis, [0.0, 0.0, 1.0])

    def _straighten(self, obs: Observation, gain: float) -> float:
        """Turns the hand (about the grasp point) to bring the tube upright; returns the tilt."""
        tilt = self._tilt(obs)
        angle = float(np.linalg.norm(tilt))
        if self.from_above:
            # the tube swings freely about the pinch axis: only the rest can be turned
            axis = self.rot @ self.pinch_axis
            axis /= np.linalg.norm(axis)
            tilt = tilt - (tilt @ axis) * axis
        turn = float(np.linalg.norm(tilt))
        if turn > 1e-6:
            self.rot = axis_angle(tilt / turn, gain * np.arcsin(min(turn, 1.0))) @ self.rot
        return angle

    def _carry(self, obs: Observation, site: np.ndarray) -> None:
        """Over the hole at the carrying height, then down to CLEAR above the top plate."""
        if self.from_above:
            self._straighten(obs, TILT_GAIN / 3)  # hanging from the pinch it tilts: straighten on the way
        offset = site - self._bottom(obs)  # where the hand holds the tube
        hole = np.array(self.place["hole"], dtype=float)
        above = np.array([*hole, self.place["top_z"] + CLEAR]) + offset
        if np.linalg.norm(above[:2] - self.ref[:2]) > 0.002:
            self._move(np.array([above[0], above[1], self.ref[2]]), SPEED_NEAR)
        elif self._move(above, SPEED_NEAR):
            self.phase, self.t_phase, self.aligned = "align_hole", self.t, 0

    def _align_hole(self, obs: Observation, site: np.ndarray) -> None:
        tilt = self._straighten(obs, TILT_GAIN / 3 if self.from_above else TILT_GAIN)
        error = np.array(self.place["hole"]) - self._bottom(obs)[:2]
        self.ref[:2] += self.hole_gain * error
        tol = PINCH_HOLE_TOL if self.from_above else HOLE_TOL
        self.aligned = self.aligned + 1 if np.linalg.norm(error) < tol and tilt < TILT_TOL else 0
        if self.aligned >= 3 or self.t - self.t_phase > ALIGN_TIMEOUT:
            self.phase = "insert"
            self.inserts += 1
            self.insert_from = (self.ref[2], self._bottom(obs)[2])

    def _insert(self, obs: Observation, site: np.ndarray) -> None:
        bottom = self._bottom(obs)
        if bottom[2] < self.place["release_z"]:
            self.phase, self.t_phase = "release", self.t
            return
        hand_down = self.insert_from[0] - self.ref[2]
        tube_down = self.insert_from[1] - bottom[2]
        if hand_down - tube_down > STUCK:  # caught on the edge of a hole: back up, align again
            self.ref[2] += BACK_UP
            if self.inserts >= MAX_INSERTS:
                self.phase, self.retreat_from, self.give_up = "retreat", self.ref.copy(), True
            else:
                self.phase, self.t_phase, self.aligned = "align_hole", self.t, 0
            return
        hole = np.array(self.place["hole"])
        if self.from_above and bottom[2] < self.place["top_z"] - ENTERED:
            # The bottom is in the top plate's hole: it pivots there. Bringing the held point
            # over the hole's centre turns the tube upright about it, whichever way it hangs
            # in the pinch, before it reaches the second plate.
            self.ref[:2] += self.hole_gain * (hole - self._held_point(obs)[:2])
        elif self.from_above:
            # a hanging tube swings as the hand goes down: full gain, half speed
            self._straighten(obs, 0.5 * TILT_GAIN)
            self.ref[:2] += self.hole_gain * (hole - bottom[:2])
        else:
            self._straighten(obs, 0.5 * TILT_GAIN)
            self.ref[:2] += 0.5 * self.hole_gain * (hole - bottom[:2])
        self.ref[2] -= INSERT_SPEED * CONTROL_DT * (0.5 if self.from_above else 1.0)

    def _release(self, obs: Observation, site: np.ndarray) -> None:
        rate = CONTROL_DT / CLOSE_TIME
        for f in FINGERS:
            self.closure[f] = max(0.0, self.closure[f] - rate)
        if all(c == 0.0 for c in self.closure.values()) and self.t - self.t_phase > CLOSE_TIME + 0.3:
            self.phase, self.retreat_from = "retreat", self.ref.copy()

    def _retreat(self, obs: Observation, site: np.ndarray) -> None:
        back = self.retreat_from + self.approach / np.linalg.norm(self.approach) * RETREAT
        if np.linalg.norm(self.ref[:2] - back[:2]) > 1e-6:
            self._move(back, SPEED_NEAR)
        elif self._move(back + [0, 0, 0.08], SPEED_NEAR):
            self.phase = "failed" if self.give_up else "done"

    def _done(self, obs: Observation, site: np.ndarray) -> None:
        pass

    _failed = _done

    @property
    def finished(self) -> bool:
        return self.phase in ("done", "failed")
