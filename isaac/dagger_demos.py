"""Demonstrations that start where a policy left the scene (DAgger, Ross et al. 2011): the
policy drives the robot for a while, then the scripted controller takes over from that state
and finishes the task; only the controller's part is recorded.

    uv run --extra pi python isaac/dagger_demos.py isaac/build/dagger_v7/s0 --episodes 60 --seed 5000

The pushed demonstrations (record_pinch_demos.py --push) leave the controller's path by a
random step; these leave it the way the policy does. LoRA v6 at step 19999 lifts nothing in
116 of 208 episodes, with the hand within 30 mm of the cap in 111 of them, and loses the tube
off the table in 26 of the 92 where it lifts it: states no demonstration starts from.

`--when carry` (v8): the policy drives until it has lifted the tube, then on for a time drawn in
CARRY_DELAY, or until it lowers the tube again away from the marked hole; never lifted, no
takeover. The controller then lifts it to its carrying height, carries it and inserts it.

Per episode: a scene from `--seed` (not the demonstrations' 0 nor the evaluations' 1000..1003,
2000..2003, 3000..3003), the policy as in pi05_mujoco.py until a time drawn in TAKEOVER, then
`Takeover`, by what it finds:

- the tube held well (upright, the pinch near its cap): up to the carrying height and on, or
  straight to the alignment if the tube is already at its hole;
- the tube held badly, still in a hole: the hand lets it go, then as below;
- the tube standing in a hole, not held: the hand goes straight up, opens, and approaches again
  (if it is open over the cap already, it goes on down);
- anything else (the tube fallen, off the rack, held badly in the air): no demonstration.

Kept if the controller ends with the tube in its hole and touches nothing new: what the hand
already rested against at the takeover is not counted while it withdraws (`withdrew_from`), and
an episode stops at the first other contact. What the policy did before is logged (`before`).
Same files as record_pinch_demos.py: `episode_<n>.npz` and `episodes.jsonl`. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import grasp_mujoco as G
import imageio.v3 as iio
import numpy as np
import rack_task as T
from pi05_mujoco import OPEN_LOOP, resize_with_pad
from record_pinch_demos import demonstrate

from h2d_skill.sim import grasp_control as GC

TAKEOVER = (4.0, 30.0)  # s of the policy before the controller takes over
# --when carry: the takeover after the policy has lifted the tube, while it carries it (v8). LoRA
# v6 at 16000 and v7r at 19999 lift it in 29 and 20 of 52 evaluation episodes and bring it to the
# marked hole in 0 and 3: they stop 1 to 2 holes away (18 to 38 mm, in every direction) and set it
# down there, or hold it over the rack until the time is up.
LIFTED = 0.03  # m, tube bottom over its starting height: the policy has lifted it
CARRY_DELAY = (0.0, 12.0)  # s after the lift before the controller takes over
CLEARED, LOW = 0.03, 0.03  # m over the rack's top plate: out of the rack; on the way down again
POLICY_MAX = 40.0  # s, an evaluation's episode: not lifted by then, no takeover
EXPERT_TIME = 45.0  # s the controller has from there
NEAR_HOLE = 0.005  # m, tube bottom to the marked hole's centre: it is at its hole
# Limits from 50 takeovers of LoRA v6 at 19999: held with the tube tilted over 9 degrees the
# lift failed 5 times of 5, under 6.1 degrees 1 of 8 (pinch 20 mm off the cap sideways)
GRIP_TILT = 8.0  # deg, tube to vertical: held well
GRIP_OFF = 0.012  # m, pinch point to the tube's grasp point, horizontally: held well
SEATED = (0.005, 10.0)  # m off its starting height, deg: the tube stands in a hole
OPEN, ABOVE = 0.1, 0.005  # gripper position, m: the open hand is over the cap, within the alignment's reach
IN_HOLE = 0.015  # m, tube bottom below the rack's top plate: let go, it falls back into its hole
GRACE = 0.2  # s after the takeover: what is touched then, the hand already rested against
WALL_TIME = 600  # s of computing for one episode (tubes knocked about make the physics slow)


class Takeover(GC.GraspController):
    """The scripted controller, started from whatever state the scene is in."""

    def take(self, obs: GC.Observation, closure: float, start: np.ndarray) -> str:
        """`closure`: the gripper position the policy last commanded; `start`: where the tube's
        bottom stood at the beginning of the episode. Returns the phase it starts in."""
        q = obs.q
        self.t = 0.0
        self.q_cmd = {n: q[n] for n in self.arm}
        self.q_hold = {n: q[n] for n in self.other_arm}
        self.ref, self.rot = self.site(q)
        self.attempt, self.correction, self.inserts = 1, np.zeros(3), 0
        self.closure = dict.fromkeys(GC.FINGERS, float(closure))
        # above the caps before moving sideways: the height of the approach's second waypoint
        self.rise_to = float(start[2] + self.grasp_offset[2] + self.approach[2] + 0.05)
        bottom = np.asarray(obs.object_pose[:3], dtype=float)
        grip = self.ref - self._held_point(obs)  # the pinch point from the tube's grasp point
        tilt = float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(self._tilt(obs))))))
        lifted = float(bottom[2] - start[2])
        held = all(obs.touch.get(f, 0.0) > GC.TOUCH_N for f in self.grip)
        self.found = {"held": bool(held), "grip_mm": [round(float(v) * 1e3, 1) for v in grip],
                      "tilt_deg": round(tilt, 1), "lifted_mm": round(lifted * 1e3, 1),
                      "touch": {int(f): round(float(v), 2) for f, v in obs.touch.items()}}
        if not held and (abs(lifted) > SEATED[0] or tilt > SEATED[1]):
            self.phase = "lost"
        elif not held and closure < OPEN and np.linalg.norm(grip[:2]) < ABOVE and grip[2] > -ABOVE:
            # open over the cap, as in the approach's last waypoints: on down from there
            self.phase, self.waypoint = "approach", 3 if grip[2] > 0.01 else 4
        elif not held:
            self.phase = "rise"
        elif tilt > GRIP_TILT or np.linalg.norm(grip[:2]) > GRIP_OFF:
            self.phase = "let_go" if bottom[2] < self.place["top_z"] - IN_HOLE else "lost"
        elif (np.linalg.norm(bottom[:2] - np.array(self.place["hole"])) < NEAR_HOLE
              and bottom[2] < self.place["top_z"] + 2 * GC.CLEAR):
            # at its hole, about to go in or partly in: align and go on down
            self.phase, self.t_phase, self.aligned = "align_hole", self.t, 0
        else:
            # anywhere else: up to the carrying height first (from its own hole, the lift as if
            # it had been grasped where it stood; lower, the tube would be carried into the caps)
            self.phase = "lift"
            self.grasped_at = self.ref - [0.0, 0.0, lifted]
            self.object_at = np.asarray(start, dtype=float).copy()
        return self.phase

    @property
    def withdrawing(self) -> bool:
        return self.phase in ("let_go", "rise")

    def _open(self) -> bool:
        rate = GC.CONTROL_DT / GC.CLOSE_TIME
        for f in GC.FINGERS:
            self.closure[f] = max(0.0, self.closure[f] - rate)
        return all(c == 0.0 for c in self.closure.values())

    def _let_go(self, obs: GC.Observation, site: np.ndarray) -> None:
        if self._open():
            self.phase = "rise"

    def _rise(self, obs: GC.Observation, site: np.ndarray) -> None:
        """Straight up as the hand is (closed, it passes between the caps), opens there, then
        the approach from above the tube."""
        up = np.array([self.ref[0], self.ref[1], max(self.ref[2], self.rise_to)])
        if self._move(up, GC.SPEED_NEAR) and self._open():
            self.phase, self.waypoint = "approach", 1


def carried(scene: T.Scene, start: np.ndarray, delay: float, state: dict) -> str | None:
    """--when carry, at each policy period: why the controller takes over now, or None. `state`
    keeps the time of the lift and whether the tube has been out of the rack."""
    bottom = scene.d.qpos[scene.obj_q:scene.obj_q + 3]
    now, top = float(scene.d.time), scene.place["top_z"]
    if "lift_s" not in state:
        if bottom[2] - start[2] > LIFTED:
            state["lift_s"] = now
        return None
    state["cleared"] = state.get("cleared", False) or bottom[2] > top + CLEARED
    off = np.linalg.norm(bottom[:2] - np.array(scene.place["hole"])) > NEAR_HOLE
    if state["cleared"] and off and bottom[2] < top + LOW:
        return "set down off the hole"  # the policy lowers the tube where it does not go in
    return "delay" if now >= state["lift_s"] + delay else None


def episode(policy, spec: dict, index: int, out: Path, video: bool = False, when: str = "any") -> dict:
    scene = T.Scene(spec)
    prompt = T.prompt(spec)
    cfg = scene.config
    q = scene.robot.observe().q
    start = scene.d.qpos[scene.obj_q:scene.obj_q + 3].copy()
    motors = T.DroidMotors(scene, q, positions=True)
    takeover = float(np.random.default_rng(spec["seed"] + 202).uniform(*TAKEOVER))
    if when == "carry":
        delay, takeover, carry = float(np.random.default_rng(spec["seed"] + 303).uniform(*CARRY_DELAY)), POLICY_MAX, {}
    wide = []

    def film(s: T.Scene) -> None:
        if video:
            wide.append(s.overview())

    # the policy, as pi05_mujoco.episode (joint position actions, touch on)
    chunk, used, tick, trigger = None, OPEN_LOOP, 0, "time"
    while tick < round(takeover * T.POLICY_HZ) * T.TICKS:
        obs = scene.robot.observe()
        if tick % T.TICKS == 0:
            if when == "carry" and (why := carried(scene, start, delay, carry)):
                trigger = why
                break  # with this tick's observation: a second observe() now would find no touch
            ext, wrist = scene.views(obs.q)
            if used >= OPEN_LOOP:
                joints, grip = scene.state(obs.q, motors.closure)
                chunk = np.asarray(policy.infer({
                    "observation/exterior_image_1_left": resize_with_pad(ext),
                    "observation/wrist_image_left": resize_with_pad(wrist),
                    "observation/joint_position": joints.astype(np.float64),
                    "observation/gripper_position": grip.astype(np.float64),
                    "observation/tactile": scene.touch().astype(np.float64), "prompt": prompt,
                    **scene.rack_request()})["actions"])
                used = 0
            motors.act(chunk[used])
            used += 1
            film(scene)
        scene.step(motors.commands(obs.q))
        tick += 1

    before = scene.result()
    result = {"index": index, "spec": spec, "prompt": prompt, "takeover_s": round(float(scene.d.time), 2),
              "before": {k: before[k] for k in ("picked", "max_lift_m", "in_hole", "hole_error_mm", "touched_others")}}
    if when == "carry":
        result |= {"trigger": trigger, "lift_s": carry.get("lift_s"), "delay_s": round(delay, 2)}
        if "lift_s" not in carry:  # the policy never lifted it: no carrying to take over
            scene.close()
            return result | {"kept": False, "phase": "not lifted", "frames": 0}
    if before["in_hole"]:  # the policy did it: nothing to demonstrate
        scene.close()
        return result | {"kept": False, "phase": "policy done", "frames": 0}
    if trigger == "time":  # the loop ran out after a step: observe the state it left
        obs = scene.robot.observe()
    hits = scene.robot.collisions
    hits.clear()
    scene.robot.collision_t.clear()
    controller = Takeover(str(G.URDF), cfg, G.grasp_offset("rack"), place=scene.place,
                          approach=G.RACK["approach"], lift=G.RACK["lift"], in_hole=True)
    result["from"] = controller.take(obs, motors.closure, start)
    result["found"] = controller.found
    if controller.phase == "lost":  # nothing this controller can demonstrate from here
        scene.close()
        return result | {"kept": False, "phase": "lost", "frames": 0}
    t0, rested = float(scene.d.time), set()

    def watch(s: T.Scene) -> bool:
        """True at the first contact that the hand was not already resting in at the takeover."""
        film(s)
        if controller.withdrawing:
            if s.d.time - t0 <= GRACE:
                rested.update(hits)
            return bool(set(hits) - rested)
        if rested and "withdrew_from" not in result:  # out: those contacts are behind
            result["withdrew_from"] = {k: round(hits.pop(k), 2) for k in sorted(rested)}
            for k in rested:
                scene.robot.collision_t.pop(k, None)
        return bool(hits)

    frames, n = demonstrate(scene, controller, closure=motors.closure, until=scene.d.time + EXPERT_TIME, on_frame=watch)
    result |= {"phase": controller.phase, "frames": n, "attempts": controller.attempt, **scene.result()}
    result["kept"] = bool(controller.phase == "done" and result["in_hole"] and not result["touched_others"])
    if result["kept"]:
        np.savez_compressed(out / f"episode_{index:04d}.npz", prompt=prompt,
                            **{k: np.stack(v[:n]) for k, v in frames.items()})
    if wide:
        iio.imwrite(out / f"episode_{index:04d}_overview.mp4", np.stack(wide), fps=T.POLICY_HZ, codec="libx264")
    scene.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=5000, help="of the episode specs: one per client, none used elsewhere")
    parser.add_argument("--server", default="ws://localhost:8000")
    parser.add_argument("--videos", type=int, default=0, help="film the first n episodes (episode_<n>_overview.mp4)")
    parser.add_argument("--rand", action="store_true", help="domain randomization (domain_rand.py, v7r)")
    parser.add_argument("--labels", action="store_true", help="the hole named by the rack's labels (v9)")
    parser.add_argument("--overlay", action="store_true", help="with --labels: the hole marked by the software's ring, not named (v10)")
    parser.add_argument("--when", choices=("any", "carry"), default="any",
                        help="any: after 4 to 30 s of the policy; carry: 0 to 12 s after it lifts the tube, "
                             "or as it sets it down off the marked hole (v8)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from h2d_skill.sim.pi_client import PolicyClient

    def too_long(*_):
        raise TimeoutError(f"over {WALL_TIME} s of computing")

    signal.signal(signal.SIGALRM, too_long)
    for attempt in range(60):  # a server compiling its first inference answers no handshake
        try:
            policy = PolicyClient(args.server)
            break
        except (TimeoutError, OSError):
            if attempt == 59:
                raise
            time.sleep(5)
    rng = np.random.default_rng(args.seed)
    specs = [T.sample_spec(rng, colors=True, rand=args.rand, labels=args.labels, overlay=args.overlay) for _ in range(args.episodes)]
    log_path = args.out / "episodes.jsonl"  # an interrupted run goes on: the logged episodes are not redone
    done = {json.loads(line)["index"] for line in log_path.open()} if log_path.exists() else set()
    kept = 0
    with open(log_path, "a") as log:
        for i, spec in enumerate(specs):
            if i in done:
                continue
            signal.alarm(WALL_TIME)
            try:
                r = episode(policy, spec, i, args.out, i < args.videos, args.when)
            except Exception as e:  # noqa: BLE001 - one bad episode must not stop the others
                r = {"index": i, "spec": spec, "kept": False, "error": repr(e)[:300]}
            signal.alarm(0)
            kept += r["kept"]
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"{i:4d} kept {kept} after {r.get('takeover_s')} s from {r.get('from')}: {r.get('phase', r.get('error'))} "
                  f"{r.get('in_hole')} {len(r.get('touched_others', {}))}", flush=True)
    policy.close()
    print("RESULT " + json.dumps({"episodes": args.episodes, "kept": kept}))


if __name__ == "__main__":
    sys.exit(main())
