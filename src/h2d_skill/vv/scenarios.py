"""What the V&V suite runs and what it takes to pass.

Seeds at or above VV_SEED_START are reserved for validation: `scripts/collect_demos.py`
refuses them, so no validation scene can end up in a training dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

from h2d_skill.deploy.perturbations import ALL, COMBINED, NOMINAL, SINGLE, Perturbation

VV_SEED_START = 100_000
TASKS = ("pick_place", "navigate")


@dataclass(frozen=True)
class Scenario:
    task: str
    perturbation: Perturbation
    seed: int

    @property
    def id(self) -> str:
        return f"{self.task}/{self.perturbation.name}/{self.seed}"


@dataclass(frozen=True)
class Suite:
    name: str
    perturbations: tuple[Perturbation, ...]
    episodes: int  # per task and perturbation
    tasks: tuple[str, ...] = TASKS

    def scenarios(self) -> list[Scenario]:
        return [
            Scenario(task, p, VV_SEED_START + i)
            for task in self.tasks for p in self.perturbations for i in range(self.episodes)
        ]


SUITES = {
    # A few minutes: is the pipeline alive?
    "smoke": Suite("smoke", (NOMINAL, COMBINED), episodes=3),
    # Nominal conditions only, enough episodes for a success rate worth quoting.
    "nominal": Suite("nominal", (NOMINAL,), episodes=50),
    # Every perturbation, one at a time and combined.
    "full": Suite("full", tuple(ALL.values()), episodes=20),
}

# Minimum success rate per kind of condition, and the navigation safety requirement.
# Provisional thresholds of this prototype: to be agreed before they gate anything real.
MIN_SUCCESS = {"nominal": 0.90, "single": 0.75, "combined": 0.60}
MAX_COLLISION_EPISODES = {"nominal": 0.0, "single": 0.10, "combined": 0.20}  # fraction of navigation episodes


def condition_kind(perturbation: Perturbation) -> str:
    if perturbation.name == NOMINAL.name:
        return "nominal"
    return "single" if perturbation in SINGLE else "combined"
