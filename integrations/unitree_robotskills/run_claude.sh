#!/usr/bin/env bash
# Lets a Claude model drive the simulated H2-D through the MCP tools and records the run.
#   UNITREE_ROBOTSKILLS_DIR=~/unitree_robotskills ./integrations/unitree_robotskills/run_claude.sh
# Variables: MODEL (default claude-opus-5-5), SEED (room layout, default 0), TASK_PROMPT.
# It uses the Claude Code login of whoever runs it; camera frames of the simulation are sent
# to the model. Output: outputs/agent_runs/<time>/{video.mp4, truth.jsonl, transcript.jsonl}.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${UNITREE_ROBOTSKILLS_DIR:?set it to a clone of unitree_robotskills}"
MODEL="${MODEL:-claude-opus-5-5}"
SEED="${SEED:-0}"
RUN="outputs/agent_runs/$(date +%Y%m%dT%H%M%S)_${MODEL}_seed${SEED}"
mkdir -p "$RUN"
PROMPT="${TASK_PROMPT:-Fetch the red can from the low shelf and stand it on the green target on the table. You start somewhere in the room: look around first to find the shelf and the table.}"

cat > "$RUN/mcp.json" <<JSON
{"mcpServers": {"robot": {
  "command": "$PWD/.venv/bin/python",
  "args": ["$PWD/integrations/unitree_robotskills/run_navi_mcp.py"],
  "env": {"UNITREE_ROBOTSKILLS_DIR": "$UNITREE_ROBOTSKILLS_DIR", "H2D_SIM_TASK": "fetch", "H2D_SIM_SEED": "$SEED",
          "H2D_SIM_VIDEO": "$PWD/$RUN/video.mp4", "H2D_SIM_LOG": "$PWD/$RUN/truth.jsonl", "MUJOCO_GL": "egl"}}}}
JSON

claude -p "$PROMPT" --model "$MODEL" \
  --mcp-config "$RUN/mcp.json" --strict-mcp-config --allowedTools "mcp__robot" \
  --append-system-prompt "$(cat integrations/unitree_robotskills/SKILL.md)" \
  --output-format stream-json --verbose > "$RUN/transcript.jsonl"
echo "$RUN"
tail -1 "$RUN/truth.jsonl"
