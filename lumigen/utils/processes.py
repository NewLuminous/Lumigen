from __future__ import annotations
import os
import shlex
import typing as t
import subprocess


def submit_job(command: t.Union[str, t.List[str]]) -> t.Optional[int]:
    """Launches a command as a subprocess and streams its output."""
    cmd = shlex.split(command, posix=True) if isinstance(command, str) and os.name != "nt" else command
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if p.stdout is not None:
            for line in p.stdout:
                print(line, end='')
    finally:
        if p.stdout and hasattr(p.stdout, "close"):
            p.stdout.close()
        p.wait()
    return p.returncode