"""Keeps the robot MCP server running and lets command-line calls reach its tools.

For agents that have a shell but no MCP client of their own: start this once, then call
tools with `robot.py`. Images returned by tools are saved as files and their paths printed.

    python tool_daemon.py RUN_DIR      # serves until `robot.py shutdown`
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent


async def main(run_dir: Path) -> None:
    frames = run_dir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "H2D_SIM_VIDEO": str(run_dir / "video.mp4"), "H2D_SIM_LOG": str(run_dir / "truth.jsonl")}
    server = StdioServerParameters(command=sys.executable, args=[str(HERE / "run_navi_mcp.py")], env=env)
    calls = (run_dir / "calls.jsonl").open("a")
    stop = asyncio.Event()
    counter = 0
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = sorted(t.name for t in (await session.list_tools()).tools)
        lock = asyncio.Lock()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal counter
            request = json.loads((await reader.readline()).decode())
            name, args = request["tool"], request.get("args", {})
            if name == "shutdown":
                reply = {"ok": True}
                stop.set()
            elif name == "tools":
                reply = {"tools": tools}
            else:
                async with lock:  # one tool at a time, like a single agent
                    counter += 1
                    try:
                        result = await session.call_tool(name, args)
                        reply = {"error": result.isError, "content": []}
                        for item in result.content:
                            if item.type == "text":
                                try:
                                    reply["content"].append(json.loads(item.text))
                                except json.JSONDecodeError:
                                    reply["content"].append(item.text)
                            elif item.type == "image":
                                path = frames / f"{counter:04d}_{name}.jpg"
                                path.write_bytes(base64.b64decode(item.data))
                                reply["content"].append({"image": str(path)})
                    except Exception as exc:
                        reply = {"error": True, "content": [f"{type(exc).__name__}: {exc}"]}
                calls.write(json.dumps({"n": counter, "tool": name, "args": args, "reply": reply}) + "\n")
                calls.flush()
            writer.write((json.dumps(reply) + "\n").encode())
            await writer.drain()
            writer.close()

        listener = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        (run_dir / "port").write_text(str(port))
        print(f"ready on 127.0.0.1:{port}, {len(tools)} tools", flush=True)
        await stop.wait()
        listener.close()
    calls.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))
