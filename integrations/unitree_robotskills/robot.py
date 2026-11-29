"""Calls one robot tool through a running tool_daemon.py.

    python robot.py RUN_DIR look camera=head
    python robot.py RUN_DIR arm_move side=right x=0.45 y=-0.1 z=0.9
    python robot.py RUN_DIR submit_sequence 'segments=[{"vx":0.3,"vyaw":0.0,"duration":2}]' frame_id=7
    python robot.py RUN_DIR tools | shutdown

Arguments are name=value; values are read as JSON when they parse (numbers, lists), else as text.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path


def main() -> None:
    run_dir, tool, *pairs = sys.argv[1:]
    args = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        try:
            args[key] = json.loads(value)
        except json.JSONDecodeError:
            args[key] = value
    port = int((Path(run_dir) / "port").read_text())
    with socket.create_connection(("127.0.0.1", port), timeout=120) as connection:
        connection.sendall((json.dumps({"tool": tool, "args": args}) + "\n").encode())
        reply = connection.makefile().readline()
    print(reply.strip())


if __name__ == "__main__":
    main()
