# Unitree RobotSkills on the simulated H2-D

[unitree_robotskills](https://github.com/unitreerobotics/unitree_robotskills) lets an LLM agent
drive Unitree's wheeled robots: the agent looks at camera frames and calls bounded tools
(`observe`, `move`, `turn`, `submit_sequence`, `stop`, ...) served over
[MCP](https://modelcontextprotocol.io). Unitree supports G1-D and R1-D; there is no H2-D.

This folder runs Unitree's navigation server, unchanged, on the simulated H2-D: a third kind
of "brain" next to a trained policy and Nav2.

| File | What it does |
|---|---|
| `sim_backend.py` | The MuJoCo navigation scene behind the three interfaces Unitree's README asks for when porting: base driver, camera, lidar scans |
| `run_navi_mcp.py` | Installs that backend in Unitree's server and starts it (MCP on stdio) |
| `check_tools.py` | Calls the tools once over MCP with no model: a wiring check |

## Setup

```bash
git clone https://github.com/unitreerobotics/unitree_robotskills ~/unitree_robotskills
export UNITREE_ROBOTSKILLS_DIR=~/unitree_robotskills
uv sync --extra robotskills
uv run --extra robotskills python integrations/unitree_robotskills/check_tools.py
```

Checked with unitree_robotskills commit `664472e`: 24 tools listed; `observe` returns the head
camera frame; `move`, `turn` and `submit_sequence` drive the base.

## With an agent

Any MCP host can start the server. For Claude Code, from the repository root:

```bash
claude mcp add robot -e UNITREE_ROBOTSKILLS_DIR=$HOME/unitree_robotskills -- \
    uv run --extra robotskills python integrations/unitree_robotskills/run_navi_mcp.py
```

Then ask for something like "look around, then drive to the table and stop in front of it".
Unitree's instructions for the agent are in
`unitree_gpt6/g1d_r1d_navigation/host/navi-persona-g1d.txt` of their repository.
`H2D_SIM_SEED=3` picks another room.

The agent sends the simulated camera frames to whichever model the host uses; nothing here
talks to a real robot.

## What is and is not the same as on a robot

- The robot profile is Unitree's G1-D profile (differential drive, 0.5 m/s, 0.6 rad/s) without
  on-board SLAMWARE: `navigate_to` and the `mapping_*` tools report that map navigation is
  not available, as on a robot without a map.
- The lidar reflex layer of the skill is active and fed by the simulated chassis lidar, whose
  model and position are assumptions (see the main README).
- The base answers with the delay and acceleration limits identified on a real G1-D, so a
  short `move` covers less ground than commanded, as the open-loop estimate of the skill
  reports.
- `get_odometry` returns the simulated pose relative to the start; on the G1-D it is an
  integral of the commands.
- Not wired: the camera page and the observer plug-in of Unitree's own host, and the
  manipulation skills (chess, sandwich, drawing), which are tied to their robots.
