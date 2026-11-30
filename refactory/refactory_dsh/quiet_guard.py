"""Run one agent shell command, and stop it once it has printed nothing for a while.

    python -I quiet_guard.py WINDOW_S -- bash -c COMMAND

DSH's bash tool runs every command of a node session through this (the
``refactory-quiet-commands`` plugin, `workers.write_patch`), with the session's own
inactivity limit as WINDOW_S (`model.DEFAULT_INACTIVITY_S`). A silent command is idle
work, as a silent model is: a hung test, a ``find /``, a long run piped through ``tail``.
It is stopped, and the agent reads why in the command's output (`STOPPED`). A command
that keeps printing runs as long as it needs.

The command runs in a process group of its own, so stopping it never reaches this
process or DSH; a stop DSH sends this process (SIGTERM, SIGINT, SIGHUP) is passed on to
that group first. Output is relayed as it comes, stdout to stdout and stderr to stderr.
The exit code is the command's (128 + N for a signal), or `STOPPED_EXIT` when stopped.

Standard library only: it runs under ``-I`` in the target's environment.
"""
from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
import time

#: What the agent reads when its command was stopped (``{quiet}`` is the window).
STOPPED = ("\n[refactory: your command printed nothing for {quiet} and was stopped; narrow "
           "it (for tests, only the test files of the code you changed). A long run piped "
           "through tail or head prints nothing until it ends.]\n")
#: The exit code of a stopped command: `timeout`'s.
STOPPED_EXIT = 124
#: How long the command's group gets to exit on SIGTERM before SIGKILL.
GRACE_S = 2.0


def quiet_words(seconds: float) -> str:
    """The window as the agent reads it: ``10 min``, ``90 s``."""
    whole = int(seconds)
    return f"{whole // 60} min" if whole >= 60 and whole % 60 == 0 else f"{whole} s"


def _end_group(proc: subprocess.Popen) -> None:
    """SIGTERM the command's process group, then SIGKILL what is left of it after `GRACE_S`
    (the leader may be gone while a descendant that ignores SIGTERM is not)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + GRACE_S
        while time.monotonic() < deadline:
            proc.poll()  # reap the leader: its zombie would keep the group alive
            os.killpg(proc.pid, 0)
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.poll()


def _write(fd: int, data: bytes) -> None:
    while data:
        try:
            data = data[os.write(fd, data):]
        except BrokenPipeError:
            return


def run(window_s: float, argv: list[str]) -> int:
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            process_group=0)

    def forward(signum: int, _frame: object) -> None:
        _end_group(proc)
        sys.exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)

    streams = {proc.stdout.fileno(): 1, proc.stderr.fileno(): 2}  # type: ignore[union-attr]
    selector = selectors.DefaultSelector()
    for fd in streams:
        selector.register(fd, selectors.EVENT_READ)
    last = time.monotonic()

    def stop() -> int:
        _write(2, STOPPED.format(quiet=quiet_words(window_s)).encode())
        _end_group(proc)
        return STOPPED_EXIT

    while streams:
        remaining = window_s - (time.monotonic() - last)
        if remaining <= 0:
            return stop()
        for key, _ in selector.select(timeout=min(remaining, 1.0)):
            data = os.read(key.fd, 65536)
            if not data:
                selector.unregister(key.fd)
                del streams[key.fd]
                continue
            _write(streams[key.fd], data)
            last = time.monotonic()
    # Both streams closed: the command (or what it left) still counts silence.
    try:
        code = proc.wait(timeout=max(0.0, window_s - (time.monotonic() - last)))
    except subprocess.TimeoutExpired:
        return stop()
    return code if code >= 0 else 128 - code


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: quiet_guard.py WINDOW_S -- COMMAND...", file=sys.stderr)
        return 2
    return run(float(argv[1]), argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
