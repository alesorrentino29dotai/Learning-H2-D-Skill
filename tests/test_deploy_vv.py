import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from h2d_skill.deploy.perturbations import ALL, COMBINED, NOMINAL, Perturbation
from h2d_skill.deploy.sim import DeploySim
from h2d_skill.sim import constants as C
from h2d_skill.training.envs import make_env
from h2d_skill.vv.policies import ExpertPolicy
from h2d_skill.vv.run import run_episode, summarize
from h2d_skill.vv.scenarios import SUITES, VV_SEED_START, Scenario, Suite


def test_validation_seeds_are_reserved():
    seeds = {s.seed for suite in SUITES.values() for s in suite.scenarios()}
    assert min(seeds) >= VV_SEED_START


@pytest.mark.parametrize("name", ["can_heavy", "gains_low", "combined"])
def test_perturbed_simulation_stays_valid(name):
    sim = DeploySim(make_env("pick_place", image_size=(48, 64)), ALL[name])
    result = run_episode(sim, ExpertPolicy(), Scenario("pick_place", ALL[name], VV_SEED_START))
    sim.env.close()
    assert result["simulation_valid"]
    assert result["max_grip_force_n"] < 500  # a diverging contact shows up as kilonewtons


def test_latency_delays_observations_and_actions():
    sim = DeploySim(make_env("navigate", image_size=(48, 64)),
                    Perturbation("latency", observation_latency=3, action_latency=2))
    first, _ = sim.reset(seed=VV_SEED_START)
    drive = sim.env.home_action()
    drive[C.BASE_SLICE] = (0.5, 0.0)
    stamps = [sim.step(drive)[0].stamp for _ in range(6)]
    sim.env.close()
    # The policy keeps seeing the first measurement until the latency has elapsed.
    assert stamps[:3] == [first.stamp] * 3 and stamps[3] > first.stamp
    assert stamps[5] == pytest.approx(first.stamp + 3 / C.FPS, abs=1e-6)


def test_summary_applies_thresholds():
    suite = Suite("t", (NOMINAL, COMBINED), episodes=2, tasks=("navigate",))
    def episode(p, success, collisions):
        return {"task": "navigate", "perturbation": p.name, "success": success, "simulation_valid": True,
                "time_s": 10.0, "collision_steps": collisions}
    rows = summarize([episode(NOMINAL, True, 0), episode(NOMINAL, True, 3),
                      episode(COMBINED, True, 0), episode(COMBINED, False, 0)], suite)
    nominal, combined = rows
    assert nominal["success_rate"] == 1.0 and not nominal["passed"]  # a collision in nominal conditions fails
    assert combined["success_rate"] == 0.5 and not combined["passed"]  # below the 60% required
