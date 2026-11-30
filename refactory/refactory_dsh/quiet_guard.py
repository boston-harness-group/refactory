"""Run one agent shell command, and stop it once it has printed nothing for a while.

    python -I quiet_guard.py WINDOW_S -- bash -c COMMAND

DSH's bash tool runs every command of a node session through this (the
``refactory-quiet-commands`` plugin, `workers.write_patch`), with the session's own
inactivity limit as WINDOW_S (`model.DEFAULT_INACTIVITY_S`). A silent command is idle
work, as a silent model is: a hung test, a ``find /``, a long run piped through ``tail``.
It is stopped, and the agent reads why in the command's output (`STOPPED`). A command
that keeps printing runs as long as it needs.

The command stays in this process's group, which DSH started it in and stops as one, so
a SIGKILL DSH sends ends the command too. This process stops the command by signalling
every other member of that group (`_end_group`), never itself or anything outside it; a
stop sent to this process alone (SIGTERM, SIGINT, SIGHUP) is passed on the same way.
Output is relayed as it comes, stdout to stdout and stderr to stderr. Once the command's
own process exits, a background process it left holding the output gets `EXIT_GRACE_S`,
as without the guard, and is left running. The exit code is the command's (128 + N for a
signal), or `STOPPED_EXIT` when stopped.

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
#: How long the rest of the command's group gets to exit on SIGTERM before SIGKILL.
GRACE_S = 2.0
#: How long, after the command's own process exits, output from a background process it
#: left is still relayed (as `sandbox.EXIT_GRACE_S`).
EXIT_GRACE_S = 2.5


def quiet_words(seconds: float) -> str:
    """The window as the agent reads it: ``10 min``, ``90 s``."""
    whole = int(seconds)
    return f"{whole // 60} min" if whole >= 60 and whole % 60 == 0 else f"{whole} s"


def _members(group: int) -> list[int]:
    """The live processes of process group ``group`` other than this one."""
    me, found = os.getpid(), []
    if os.path.isdir("/proc/self"):
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == me:
                continue
            try:
                with open(f"/proc/{name}/stat", "rb") as stat:
                    fields = stat.read().rsplit(b")", 1)[1].split()
            except OSError:
                continue
            if fields[0] != b"Z" and int(fields[2]) == group:
                found.append(int(name))
        return found
    table = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True,
                           text=True).stdout
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 3 and int(parts[1]) == group and int(parts[0]) != me \
                and not parts[2].startswith("Z"):
            found.append(int(parts[0]))
    return found


def _end_group(proc: subprocess.Popen) -> None:
    """SIGTERM every other member of this group, then SIGKILL what is left after
    `GRACE_S` (the command may be gone while a child that ignores SIGTERM is not)."""
    group = os.getpgrp()
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(group, signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)
    deadline = time.monotonic() + GRACE_S
    while time.monotonic() < deadline:
        proc.poll()  # reap the command: its zombie is no member
        if not _members(group):
            return
        time.sleep(0.05)
    for pid in _members(group):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    proc.poll()


def _write(fd: int, data: bytes) -> None:
    while data:
        try:
            data = data[os.write(fd, data):]
        except BrokenPipeError:
            return


def _code(returncode: int) -> int:
    return returncode if returncode >= 0 else 128 - returncode


def run(window_s: float, argv: list[str]) -> int:
    if os.getpgrp() != os.getpid():
        # Not started as a group's leader (DSH starts it as one): make the group, so
        # ending it reaches nothing outside the command.
        os.setpgid(0, 0)
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def forward(signum: int, _frame: object) -> None:
        _end_group(proc)
        os._exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)

    def stop() -> int:
        _write(2, STOPPED.format(quiet=quiet_words(window_s)).encode())
        _end_group(proc)
        return STOPPED_EXIT

    streams = {proc.stdout.fileno(): 1, proc.stderr.fileno(): 2}  # type: ignore[union-attr]
    selector = selectors.DefaultSelector()
    for fd in streams:
        selector.register(fd, selectors.EVENT_READ)
    last = time.monotonic()
    exited_at: float | None = None
    while streams:
        now = time.monotonic()
        if exited_at is None and proc.poll() is not None:
            exited_at = now
        if exited_at is not None:
            if now - exited_at >= EXIT_GRACE_S:
                return _code(proc.returncode)
            wait = exited_at + EXIT_GRACE_S - now
        elif now - last >= window_s:
            return stop()
        else:
            wait = window_s - (now - last)
        for key, _ in selector.select(timeout=min(wait, 0.25)):
            data = os.read(key.fd, 65536)
            if not data:
                selector.unregister(key.fd)
                del streams[key.fd]
                continue
            _write(streams[key.fd], data)
            last = time.monotonic()
    # Both streams closed: a command still running counts its silence from its last output.
    try:
        return _code(proc.wait(timeout=max(0.0, window_s - (time.monotonic() - last))))
    except subprocess.TimeoutExpired:
        return stop()


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: quiet_guard.py WINDOW_S -- COMMAND...", file=sys.stderr)
        return 2
    return run(float(argv[1]), argv[3:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
