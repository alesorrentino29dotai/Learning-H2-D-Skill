"""Scripted grasp from the shelf through the manipulation tools, with no language model.

It cheats where an agent may not: it starts at the shelf and reads the can position from the
debug tool. It checks the wiring of the tools and that a grasp made through them holds.

    export UNITREE_ROBOTSKILLS_DIR=/path/to/unitree_robotskills
    uv run --extra robotskills python integrations/unitree_robotskills/check_manipulation.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent


def data(result) -> dict:
    for item in result.content:
        if item.type == "text":
            return json.loads(item.text)
    return {}


async def main() -> int:
    env = {**os.environ, "H2D_SIM_TASK": "fetch", "H2D_SIM_DEBUG": "1", "H2D_SIM_START": "shelf",
           "H2D_SIM_SEED": os.environ.get("H2D_SIM_SEED", "0")}
    server = StdioServerParameters(command=sys.executable, args=[str(HERE / "run_navi_mcp.py")], env=env)
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        async def call(name, **args):
            result = await session.call_tool(name, args)
            out = data(result)
            print(f"{name}({args}) -> {json.dumps(out)[:230]}")
            return out

        await call("head", pitch_deg=30)
        seen = await session.call_tool("look", {"camera": "head"})
        print("look ->", [i.type for i in seen.content])
        await call("lift", height_m=-0.45)
        truth = await call("debug_state")
        x, y, z = truth["can_robot_frame"]
        side = "left" if y > 0 else "right"
        outer = 0.10 if side == "left" else -0.10
        probe = await call("locate", camera="head", u=320, v=240)
        assert probe["ok"]
        await call("arm_move", side=side, x=x, y=y + outer, z=z + 0.20)   # above and beside
        await call("arm_move", side=side, x=x, y=y + outer, z=z + 0.01)   # down beside the can
        at_can = await call("arm_move", side=side, x=x, y=y, z=z + 0.01)   # sideways onto it
        grasp = await call("hand", side=side, closure=1.0)
        await call("arm_move", side=side, x=x - 0.12, y=y, z=z + 0.08)     # lift it off and pull back
        await call("lift", height_m=0.0)
        await call("move", direction="backward", distance_m=0.4)
        held = await call("arm_state")
        truth = await call("debug_state")
        force = held[side]["hand_force_n"]
        can_z = truth["can_robot_frame"][2]
        ok = at_can.get("reached") and grasp["hand_force_n"] > 2 and force > 2 and can_z > z + 0.3
        print(f"\ngrasped with the {side} hand: reached={at_can.get('reached')}, force {force} N, "
              f"can {can_z - z:+.2f} m above the shelf board -> {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
