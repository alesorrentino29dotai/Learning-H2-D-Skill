"""Calls the navigation tools once over MCP, with no language model: a wiring check.

    export UNITREE_ROBOTSKILLS_DIR=/path/to/unitree_robotskills
    uv run --extra robotskills python integrations/unitree_robotskills/check_tools.py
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


def summary(result) -> str:
    parts = []
    for item in result.content:
        if item.type == "text":
            try:
                data = json.loads(item.text)
                keep = {k: data[k] for k in ("ok", "status", "moved_m", "turned_deg", "turned_rad", "error",
                                             "robot_connected", "camera_connected", "frame_id", "state")
                        if isinstance(data, dict) and k in data}
                parts.append(json.dumps(keep or data, ensure_ascii=False)[:300])
            except json.JSONDecodeError:
                parts.append(item.text[:200])
        elif item.type == "image":
            parts.append(f"<image {item.mimeType}, {len(item.data) * 3 // 4} bytes>")
    return ("ERROR " if result.isError else "") + " | ".join(parts)


async def main() -> int:
    server = StdioServerParameters(
        command=sys.executable, args=[str(HERE / "run_navi_mcp.py")], env={**os.environ})
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = [t.name for t in (await session.list_tools()).tools]
        print(f"{len(tools)} tools: {', '.join(tools)}")
        calls = [
            ("get_status", {}),
            ("observe", {}),
            ("move", {"direction": "forward", "distance_m": 0.5}),
            ("turn", {"angle_deg": 45}),
            ("submit_sequence", {"segments": [{"vx": 0.3, "vyaw": 0.2, "duration": 2.0}]}),
            ("sequence_status", {}),
            ("stop", {}),
            ("get_odometry", {}),
        ]
        failed = 0
        for name, args in calls:
            if name == "submit_sequence":  # the tool wants the frame the plan was made from
                frame = await session.call_tool("observe", {})
                for item in frame.content:
                    if item.type == "text" and "frame_id" in item.text:
                        args = {**args, "frame_id": json.loads(item.text)["frame_id"]}
            result = await session.call_tool(name, args)
            failed += bool(result.isError)
            print(f"{name}({json.dumps(args)}) -> {summary(result)}")
            if name == "submit_sequence":
                await asyncio.sleep(2.5)
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
