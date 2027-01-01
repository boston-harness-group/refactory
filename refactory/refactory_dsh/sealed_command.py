"""One command run sealed in a folder, under the whole-step cap: its exit status, its
output and its time.

A command a step runs itself, outside a DSH session -- a grader's test command on a
candidate, say -- runs here, under the seal a sealed step's commands run under
(``seal.runner_command`` for the folder) and under the same cap on the whole of what it
starts (``seal.step_cap``: memory, swap and processes, where the machine can cap them),
so one candidate cannot take the machine's memory. The command reads and writes the
folder only, beside the system's programs and libraries, with no network.

Its standard error is merged into its output in the order written; the output is read as
UTF-8 with anything else replaced, and kept to its last ``output_chars``. A command that
runs over its time is ended, with every process it left in its seal
(``seal_reaper.reap``), and its output so far kept. A seal that cannot be set up (its
runner's ``refactory-seal:`` failure) is a ``seal.SealError``: the command did not run.
However it ends, a delegated cgroup the cap made is removed (``workspace.release_cgroup``).

This module has one job: that run.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from refactory_dsh import seal, seal_reaper
from refactory_dsh.workspace import release_cgroup

#: The exit status a seal's runner exits with when it cannot set the seal up.
SEAL_FAILED = 97
#: The characters of a command's output kept by default: its last ones, where a program
#: puts its summary.
OUTPUT_CHARS = 400_000


@dataclass(frozen=True)
class SealedRun:
    """A sealed run of a command: its ``exit`` status (``None`` when it ran over its time),
    its ``output``, how many ``seconds`` it took, and how its whole was capped (``cap``,
    ``seal.StepCap.how``)."""

    exit: int | None
    output: str
    seconds: float
    cap: str = ""

    @property
    def timed_out(self) -> bool:
        return self.exit is None


def run(folder: Path, command: Sequence[str], *, timeout_s: float,
        output_chars: int = OUTPUT_CHARS) -> SealedRun:
    """``command`` (an argv) run sealed in ``folder`` under the whole-step cap (see the
    module docstring)."""
    where = os.path.realpath(folder)
    cap = seal.step_cap(Path(where))
    try:
        argv = [*seal.runner_command(Path(where), cap=cap), "--", *command]
        started = time.monotonic()
        try:
            done = subprocess.run(argv, cwd=where, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=max(1.0, float(timeout_s)))
        except subprocess.TimeoutExpired as exc:
            # The timeout kills the runner, which then cannot end what it started.
            seal_reaper.reap(where)
            return SealedRun(None, _text(exc.output, output_chars),
                             time.monotonic() - started, cap.how)
        output = _text(done.stdout, output_chars)
        if done.returncode == SEAL_FAILED and seal.FAILURE in output:
            raise seal.SealError(output.strip().splitlines()[-1][:500])
        return SealedRun(done.returncode, output, time.monotonic() - started, cap.how)
    finally:
        release_cgroup(where, cap.cgroup)


def _text(data: bytes | str | None, most: int) -> str:
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else (data or "")
    return text[-most:]
