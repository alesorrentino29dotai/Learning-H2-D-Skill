"""Demonstrations that start where a policy left the scene (DAgger, Ross et al. 2011): the
policy drives the robot for a while, then the scripted controller takes over from that state
and finishes the task; only the controller's part is recorded.

    uv run --extra pi python isaac/dagger_demos.py isaac/build/dagger_v7/s0 --episodes 60 --seed 5000

The pushed demonstrations (record_pinch_demos.py --push) leave the controller's path by a
random step; these leave it the way the policy does. LoRA v6 at step 19999 lifts nothing in
116 of 208 episodes, with the hand within 30 mm of the cap in 111 of them, and loses the tube
off the table in 26 of the 92 where it lifts it: states no demonstration starts from.

Per episode: a scene from `--seed` (not the demonstrations' 0 nor the evaluations' 1000..1003,
2000..2003, 3000..3003), the policy as in pi05_mujoco.py until a time drawn in TAKEOVER, then
`Takeover`: with the tube in the pinch the controller carries on (up to the carrying height
first, or straight to the alignment if the tube is at its hole), otherwise it opens the hand,
goes straight up and starts the approach again. Kept if the
controller ends with the tube in its hole and nothing else is touched after the takeover
(what the policy touched before is logged, `before`). Same files as record_pinch_demos.py:
`episode_<n>.npz` and `episodes.jsonl`. Synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
EXPERT_TIME = 45.0  # s the controller has from there
NEAR_HOLE = 0.005  # m, tube bottom to the marked hole's centre: it is at its hole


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
        if not all(obs.touch.get(f, 0.0) > GC.TOUCH_N for f in self.grip):
            self.phase = "rise"
        elif (np.linalg.norm(bottom[:2] - np.array(self.place["hole"])) < NEAR_HOLE
              and bottom[2] < self.place["top_z"] + 2 * GC.CLEAR):
            # held at its hole, about to go in or partly in: align and go on down
            self.phase, self.t_phase, self.aligned = "align_hole", self.t, 0
        else:
            # held anywhere else: up to the carrying height first (from its own hole, the lift as
            # if it had been grasped where it stood; lower, the tube would be carried into the caps)
            self.phase = "lift"
            self.grasped_at = self.ref - [0.0, 0.0, bottom[2] - start[2]]
            self.object_at = np.asarray(start, dtype=float).copy()
        return self.phase

    def _rise(self, obs: GC.Observation, site: np.ndarray) -> None:
        """Opens the hand and goes straight up, then the approach from above the tube."""
        rate = GC.CONTROL_DT / GC.CLOSE_TIME
        for f in GC.FINGERS:
            self.closure[f] = max(0.0, self.closure[f] - rate)
        up = self._move(np.array([self.ref[0], self.ref[1], max(self.ref[2], self.rise_to)]), GC.SPEED_NEAR)
        if up and all(c == 0.0 for c in self.closure.values()):
            self.phase, self.waypoint = "approach", 1


def episode(policy, spec: dict, index: int, out: Path, video: bool = False) -> dict:
    scene = T.Scene(spec)
    prompt = T.prompt(spec)
    cfg = scene.config
    q = scene.robot.observe().q
    start = scene.d.qpos[scene.obj_q:scene.obj_q + 3].copy()
    motors = T.DroidMotors(scene, q, positions=True)
    takeover = float(np.random.default_rng(spec["seed"] + 202).uniform(*TAKEOVER))
    wide = []

    def film(s: T.Scene) -> None:
        if video:
            wide.append(s.overview())

    # the policy, as pi05_mujoco.episode (joint position actions, touch on)
    chunk, used, tick = None, OPEN_LOOP, 0
    while tick < round(takeover * T.POLICY_HZ) * T.TICKS:
        obs = scene.robot.observe()
        if tick % T.TICKS == 0:
            ext, wrist = scene.views(obs.q)
            if used >= OPEN_LOOP:
                joints, grip = scene.state(obs.q, motors.closure)
                chunk = np.asarray(policy.infer({
                    "observation/exterior_image_1_left": resize_with_pad(ext),
                    "observation/wrist_image_left": resize_with_pad(wrist),
                    "observation/joint_position": joints.astype(np.float64),
                    "observation/gripper_position": grip.astype(np.float64),
                    "observation/tactile": scene.touch().astype(np.float64), "prompt": prompt})["actions"])
                used = 0
            motors.act(chunk[used])
            used += 1
            film(scene)
        scene.step(motors.commands(obs.q))
        tick += 1

    before = scene.result()
    result = {"index": index, "spec": spec, "prompt": prompt, "takeover_s": round(float(scene.d.time), 2),
              "before": {k: before[k] for k in ("picked", "max_lift_m", "in_hole", "hole_error_mm", "touched_others")}}
    if before["in_hole"]:  # the policy did it: nothing to demonstrate
        scene.close()
        return result | {"kept": False, "phase": "policy done", "frames": 0}
    obs = scene.robot.observe()
    scene.robot.collisions.clear()
    scene.robot.collision_t.clear()
    controller = Takeover(str(G.URDF), cfg, G.grasp_offset("rack"), place=scene.place,
                          approach=G.RACK["approach"], lift=G.RACK["lift"], in_hole=True)
    result["from"] = controller.take(obs, motors.closure, start)
    frames, n = demonstrate(scene, controller, closure=motors.closure, until=scene.d.time + EXPERT_TIME, on_frame=film)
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from h2d_skill.sim.pi_client import PolicyClient

    policy = PolicyClient(args.server)
    rng = np.random.default_rng(args.seed)
    specs = [T.sample_spec(rng, colors=True) for _ in range(args.episodes)]
    log_path = args.out / "episodes.jsonl"  # an interrupted run goes on: the logged episodes are not redone
    done = {json.loads(line)["index"] for line in log_path.open()} if log_path.exists() else set()
    kept = 0
    with open(log_path, "a") as log:
        for i, spec in enumerate(specs):
            if i in done:
                continue
            try:
                r = episode(policy, spec, i, args.out, i < args.videos)
            except Exception as e:  # noqa: BLE001 - one bad episode must not stop the others
                r = {"index": i, "spec": spec, "kept": False, "error": repr(e)[:300]}
            kept += r["kept"]
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"{i:4d} kept {kept} after {r.get('takeover_s')} s from {r.get('from')}: {r.get('phase', r.get('error'))} "
                  f"{r.get('in_hole')} {len(r.get('touched_others', {}))}", flush=True)
    policy.close()
    print("RESULT " + json.dumps({"episodes": args.episodes, "kept": kept}))


if __name__ == "__main__":
    sys.exit(main())
