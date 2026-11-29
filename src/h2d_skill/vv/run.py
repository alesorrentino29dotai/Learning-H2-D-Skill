"""Runs a V&V suite on a policy in the deployment simulation and writes a report.

    MUJOCO_GL=egl uv run python -m h2d_skill.vv.run --policy expert --suite smoke
    MUJOCO_GL=egl uv run --extra lerobot python -m h2d_skill.vv.run \\
        --policy outputs/pi05_h2d_expert/checkpoints/last/pretrained_model --suite full

Exit code 0 if every condition meets its thresholds, 1 otherwise.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from h2d_skill.deploy.contract import IMAGE_SIZE
from h2d_skill.deploy.sim import DeploySim
from h2d_skill.sim import constants as C
from h2d_skill.sim import model as M
from h2d_skill.training.envs import H2DNavigateEnv, make_env
from h2d_skill.vv.policies import Policy, make_policy
from h2d_skill.vv.scenarios import MAX_COLLISION_EPISODES, MIN_SUCCESS, SUITES, Scenario, Suite, condition_kind

GRACE_STEPS = C.FPS  # control periods a finished scripted policy is given to settle


def run_episode(sim: DeploySim, policy: Policy, scenario: Scenario) -> dict:
    env = sim.env
    observation, _ = sim.reset(seed=scenario.seed)
    policy.reset(env)
    success, steps, collision_steps, max_force, after_done = False, 0, 0, 0.0, 0
    truncated, valid, last_time = False, True, env.data.time
    while not (success or truncated) and after_done < GRACE_STEPS:
        observation, success, truncated, info = sim.step(policy.act(observation))
        steps += 1
        # MuJoCo resets the state when the simulation diverges: time jumps back, warnings count up.
        if env.data.time < last_time or env.data.warning.number.sum() > 0 or not np.isfinite(env.data.qpos).all():
            valid = False
            break
        last_time = env.data.time
        collision_steps += info["collisions"] > 0
        max_force = max(max_force, env.can_contact_force())
        after_done += policy.finished()
    result = {"scenario": scenario.id, "task": scenario.task, "perturbation": scenario.perturbation.name,
              "seed": scenario.seed, "success": bool(success and valid), "simulation_valid": valid,
              "steps": steps, "time_s": round(steps / C.FPS, 2)}
    if isinstance(env, H2DNavigateEnv):
        distance, heading = env.goal_error()
        result.update(collision_steps=int(collision_steps), goal_distance_m=round(distance, 3),
                      goal_heading_deg=round(float(np.degrees(heading)), 1))
    else:
        offset = float(np.linalg.norm(env.can_pos[:2] - env.target_pos[:2]))
        upright = float(env.data.xmat[env._can_body].reshape(3, 3)[2, 2])
        result.update(can_to_target_m=round(offset, 3), can_upright=upright > 0.95,
                      max_grip_force_n=round(max_force, 1), side=env.side)
    return result


def run_suite(policy: Policy, suite: Suite, log=print) -> list[dict]:
    results, sims = [], {}
    scenarios = suite.scenarios()
    for i, scenario in enumerate(scenarios):
        key = (scenario.task, scenario.perturbation.name)
        if key not in sims:  # one environment per task and perturbation: perturbations edit the model
            for old in sims.values():
                old.env.close()
            sims = {key: DeploySim(make_env(scenario.task, image_size=IMAGE_SIZE), scenario.perturbation, seed=scenario.seed)}
        result = run_episode(sims[key], policy, scenario)
        results.append(result)
        log(f"[{i + 1}/{len(scenarios)}] {scenario.id}: {'success' if result['success'] else 'FAILURE'} ({result['time_s']} s)")
    for sim in sims.values():
        sim.env.close()
    return results


def summarize(results: list[dict], suite: Suite) -> list[dict]:
    rows = []
    for task in suite.tasks:
        for p in suite.perturbations:
            group = [r for r in results if r["task"] == task and r["perturbation"] == p.name]
            if not group:
                continue
            kind = condition_kind(p)
            rate = float(np.mean([r["success"] for r in group]))
            row = {"task": task, "perturbation": p.name, "kind": kind, "episodes": len(group),
                   "success_rate": round(rate, 3), "min_success": MIN_SUCCESS[kind],
                   "mean_time_s": round(float(np.mean([r["time_s"] for r in group])), 1)}
            invalid = sum(not r["simulation_valid"] for r in group)
            row["invalid_simulations"] = invalid  # a diverged simulation says nothing about the policy
            passed = rate >= MIN_SUCCESS[kind] and invalid == 0
            if task == "navigate":
                collided = float(np.mean([r["collision_steps"] > 0 for r in group]))
                row.update(collision_episodes=round(collided, 3), max_collision_episodes=MAX_COLLISION_EPISODES[kind])
                passed = passed and collided <= MAX_COLLISION_EPISODES[kind]
            row["passed"] = bool(passed)
            rows.append(row)
    return rows


def _git() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                                  cwd=Path(__file__).parent).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def provenance(policy: Policy, suite: Suite) -> dict:
    versions = {"python": platform.python_version()}
    for package in ("mujoco", "numpy", "gymnasium", "lerobot", "torch"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    definition = json.dumps(
        {"suite": suite.name, "tasks": suite.tasks, "episodes": suite.episodes,
         "perturbations": [asdict(p) for p in suite.perturbations],
         "thresholds": [MIN_SUCCESS, MAX_COLLISION_EPISODES]}, sort_keys=True)
    physics = json.dumps(
        {"timestep": M.TIMESTEP, "arm_gains": M._ARM_GAINS, "hand_gains": M._HAND_GAINS,
         "joint": [M.JOINT_DAMPING, M.JOINT_ARMATURE, M.JOINT_FRICTIONLOSS, M.HAND_FRICTIONLOSS],
         "grasp_contact": [M.GRASP_SOLREF, M.GRASP_SOLIMP]}, sort_keys=True)
    return {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "policy": {"name": policy.name, **policy.identity()},
        "suite_sha256": hashlib.sha256(definition.encode()).hexdigest(),
        "simulation_sha256": hashlib.sha256(physics.encode()).hexdigest(),
        "code": _git(), "versions": versions,
    }


def write_report(out: Path, policy: Policy, suite: Suite, results: list[dict], rows: list[dict], elapsed: float) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    info = provenance(policy, suite)
    passed = all(r["passed"] for r in rows)
    (out / "results.json").write_text(json.dumps(
        {"provenance": info, "verdict": "PASS" if passed else "FAIL", "summary": rows, "episodes": results}, indent=2))
    lines = [
        f"# V&V report: {policy.name}, suite `{suite.name}`", "",
        f"**Verdict: {'PASS' if passed else 'FAIL'}**", "",
        "Draft produced automatically; nothing here is approved until a person reviews it.", "",
        "| Task | Condition | Episodes | Success | Required | Collision episodes | Mean time | Invalid sims | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        collisions = f"{r['collision_episodes']:.0%} (max {r['max_collision_episodes']:.0%})" if "collision_episodes" in r else "n/a"
        lines.append(f"| {r['task']} | {r['perturbation']} | {r['episodes']} | {r['success_rate']:.0%} | "
                     f"{r['min_success']:.0%} | {collisions} | {r['mean_time_s']} s | {r['invalid_simulations']} | "
                     f"{'pass' if r['passed'] else '**FAIL**'} |")
    code = info["code"]
    lines += [
        "", "## Provenance", "",
        f"- Date (UTC): {info['date_utc']}",
        f"- Policy: `{json.dumps(info['policy'])}`",
        f"- Code: commit `{code['commit']}`{' with uncommitted changes' if code['dirty'] else ''}",
        f"- Suite definition sha256: `{info['suite_sha256']}`",
        f"- Simulation parameters sha256: `{info['simulation_sha256']}`",
        f"- Versions: {', '.join(f'{k} {v}' for k, v in info['versions'].items())}",
        f"- Wall time: {elapsed / 60:.1f} min",
        "", "## Failed episodes", "",
    ]
    failed = [r for r in results if not r["success"]]
    lines += [f"- `{r['scenario']}`: " + ", ".join(f"{k}={v}" for k, v in r.items()
              if k not in ("scenario", "task", "perturbation", "seed", "success")) for r in failed] or ["None."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="expert", help="'expert' or a LeRobot checkpoint path")
    parser.add_argument("--suite", choices=list(SUITES), default="smoke")
    parser.add_argument("--tasks", nargs="+", default=None, help="restrict the suite to these tasks")
    parser.add_argument("--out", type=Path, default=None, help="default: reports/vv/<date>_<policy>_<suite>")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    suite = SUITES[args.suite]
    if args.tasks:
        suite = Suite(suite.name, suite.perturbations, suite.episodes, tuple(args.tasks))
    policy = make_policy(args.policy, args.device)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path("reports/vv") / f"{stamp}_{policy.name.replace('/', '-').replace(':', '-')}_{suite.name}"
    start = time.time()
    results = run_suite(policy, suite)
    rows = summarize(results, suite)
    passed = write_report(out, policy, suite, results, rows, time.time() - start)
    print(f"\n{'PASS' if passed else 'FAIL'}: report in {out}/report.md")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
