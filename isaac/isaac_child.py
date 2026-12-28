"""Runs one Isaac Sim process for a script that starts one per episode.

Kit sometimes never returns from its shutdown ("Simulation App Shutting Down" is the log's last
line, the process spins for hours), after the episode's result is already on disk. So the
process is given a short time to end once its result file is written, and is stopped after that.
"""

import subprocess
import time
from pathlib import Path

GRACE = 90.0  # seconds a process may take to shut down after writing its result


def run(command: list[str], log, done: Path, grace: float = GRACE) -> None:
    """Runs `command` with its output in `log`, until it ends or `grace` after it wrote `done`."""
    started = time.time()
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    written = None
    while process.poll() is None:
        time.sleep(1.0)
        if written is None and done.exists() and done.stat().st_mtime >= started:
            written = time.time()
        if written is not None and time.time() - written > grace:
            process.kill()
            process.wait()
            print(f"stopped a process that did not shut down {grace:.0f} s after writing {done.name}", flush=True)
