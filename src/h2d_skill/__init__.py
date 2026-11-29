"""Prototype: Unitree H2-D in MuJoCo, for training and validating manipulation and navigation policies.

- `h2d_skill.sim`: robot model, base response, sensors (shared physics).
- `h2d_skill.training`: Gymnasium environments, scripted experts, teleoperation. No ROS.
- `h2d_skill.deploy`: robot contract, deployment simulation with perturbations and latency.
- `h2d_skill.vv`: verification and validation scenarios, metrics and reports.
"""

from h2d_skill.training.envs import H2DNavigateEnv, H2DPickPlaceEnv, make_env

__all__ = ["H2DNavigateEnv", "H2DPickPlaceEnv", "make_env"]
