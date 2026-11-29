"""Runs Unitree's navigation MCP server (unitree_robotskills) against the simulated H2-D.

    export UNITREE_ROBOTSKILLS_DIR=/path/to/unitree_robotskills      # a clone of the Unitree repo
    uv run --extra robotskills python integrations/unitree_robotskills/run_navi_mcp.py

It speaks MCP on stdio, so an MCP host (Claude Code, Claude Desktop, ...) starts it itself.
Unitree's code is used as it is: this script injects a simulated base, camera and lidar where
their server would otherwise connect to a G1-D, then hands over to it.

Environment:
    H2D_SIM_SEED    room layout (default 0)
    H2D_SIM_TASK    navigate (default) or fetch; fetch adds the shelf and the manipulation tools
                    of agent_tools.py (arms, hands, lift, head, look, locate)
    H2D_SIM_VIDEO   path of an .mp4 to record (outside view next to the head camera)
    H2D_SIM_LOG     path of a .jsonl file with one line of ground truth per second
    H2D_SIM_DEBUG   1 adds a `debug_state` tool with ground truth, and H2D_SIM_START=shelf|table
                    starts the robot at that piece of furniture: for wiring checks, not for agents
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL = "unitree_gpt6/g1d_r1d_navigation/src/navi_agent"


def skill_dir() -> Path:
    root = os.environ.get("UNITREE_ROBOTSKILLS_DIR")
    if not root:
        sys.exit("set UNITREE_ROBOTSKILLS_DIR to a clone of https://github.com/unitreerobotics/unitree_robotskills")
    path = Path(root).expanduser() / SKILL
    if not (path / "navi_mcp_server.py").is_file():
        sys.exit(f"navigation skill not found in {path}")
    return path


def build():
    """Returns (server module, backend) with the simulated robot installed in Unitree's server."""
    sys.path.insert(0, str(skill_dir()))
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("NAVI_OBSERVER_PORT", "0")

    import driver_factory  # Unitree
    from config import load_config  # Unitree
    from core.driver import HeadlessDriver  # Unitree
    from services.lidar import LidarGuard  # Unitree
    from services.robots.profile import G1D  # Unitree
    from sim_backend import SimBackend, SimCamera, SimRobot

    cfg = load_config()
    cfg.setdefault("robot", {})["model"] = "g1d"
    # H2-D drives like the G1-D (differential, no sideways motion); no on-board SLAMWARE here.
    profile = dataclasses.replace(
        G1D, has_slamware=False, lidar_topic="simulated", reason="simulated H2-D (MuJoCo), G1-D profile")

    task = os.environ.get("H2D_SIM_TASK", "navigate")
    debug = os.environ.get("H2D_SIM_DEBUG") == "1"
    backend = SimBackend(seed=int(os.environ.get("H2D_SIM_SEED", "0")), task=task,
                         video=os.environ.get("H2D_SIM_VIDEO"), log=os.environ.get("H2D_SIM_LOG"),
                         start_at=os.environ.get("H2D_SIM_START") if debug else None)
    robot = SimRobot(backend, profile)
    driver = HeadlessDriver(cfg=cfg, camera_cfg=None, robot=robot)
    driver.profile = profile
    driver.camera_cfg = {"eye": "full"}
    driver.connect(wait_robot_data=True)
    if not backend.ready:
        sys.exit(f"simulation failed to start: {backend.error}")
    driver.camera = SimCamera(backend, max_frame_age_s=float(cfg.get("camera", {}).get("max_frame_age_s", 1.0)))
    driver_factory._driver = driver

    import navi_mcp_server as server  # Unitree; reads driver_factory when its tools are called

    lidar_cfg = server._section("lidar")
    # Unitree's default keeps 0.45 m in front of the base. Reaching into a shelf or over a table
    # needs the base almost against the furniture, so the manipulation task lets it creep closer.
    stop_m, slow_m = (0.12, 0.6) if task == "fetch" else (lidar_cfg["stop_m"], lidar_cfg["slow_m"])
    guard = LidarGuard(
        stop_m=stop_m, slow_m=slow_m, max_age_s=lidar_cfg["max_age_s"],
        require=True, yaw_offset_deg=lidar_cfg["yaw_offset_deg"],
        corridor_half_width_m=lidar_cfg.get("corridor_half_width_m", 0.0), topic="simulated",
        rear_blind=True,  # the chassis lidar covers 270 degrees: reversing is unprotected, not forbidden
    )
    backend.scan_sink = guard.feed
    server._lidar = guard  # the server would otherwise subscribe to a DDS scan topic

    if task == "fetch":
        import agent_tools

        agent_tools.register(server.mcp, backend)
    if debug:
        @server.mcp.tool()
        def debug_state() -> dict:
            """Ground truth of the simulation. For wiring checks only."""
            return backend.state()
    return server, backend


def main() -> None:
    server, backend = build()
    server._start_observer()
    try:
        server.mcp.run()
    finally:
        if server._seq_exec is not None:
            server._seq_exec.close()
        driver = sys.modules["driver_factory"].current_driver()
        if driver is not None:
            driver.close()


if __name__ == "__main__":
    main()
