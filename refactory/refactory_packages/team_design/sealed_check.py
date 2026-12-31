"""A test command run sealed in a folder: its exit status, its output and its time.

The team's grader (``grader.py``) runs a design run's test command in a fresh clone of each
candidate (``store.clone``), under the seal every sealed step's commands run under
(``seal.runner_command`` for the folder): the command reads and writes that folder only,
beside the system's programs and libraries, with no network and none of the run's
variables, so a candidate's tests cannot read the run's records or reach anything else, as
a build session cannot. This module has one job: that run.

The command is ``/bin/sh -c <command>`` in the folder, with Python's user site off
(``ENV``): the seal makes the folder HOME, where a candidate's ``.pth`` file or
``usercustomize.py`` in the user site would run at every Python's start, before the op's
runner (``reports.py``) binds anything. Its standard error is merged into its output in
the order written; the output is read as UTF-8 with anything else replaced, and kept to
its last ``OUTPUT_CHARS``. A command that runs over its time is ended, with every
process it left in its seal (``seal_reaper.reap``), and its output so far kept. A seal that
cannot be set up (its runner's ``refactory-seal:`` failure) is a ``seal.SealError``: the
command did not run.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from refactory_dsh import seal, seal_reaper

#: The characters of a command's output kept: its last ones, where test runners put their
#: summaries.
OUTPUT_CHARS = 400_000
#: The exit status a seal's runner exits with when it cannot set the seal up.
SEAL_FAILED = 97
#: What the command's environment adds to the seal's (see the module docstring).
ENV = ("PYTHONNOUSERSITE=1",)


@dataclass(frozen=True)
class CheckRun:
    """A sealed run of a command: its ``exit`` status (``None`` when it ran over its time),
    its ``output`` and how many ``seconds`` it took."""

    exit: int | None
    output: str
    seconds: float

    @property
    def timed_out(self) -> bool:
        return self.exit is None


def run(folder: Path, command: str, *, timeout_s: float) -> CheckRun:
    """``command`` run sealed in ``folder`` (see the module docstring)."""
    where = os.path.realpath(folder)
    argv = [*seal.runner_command(Path(where)), "--", "/usr/bin/env", *ENV, "/bin/sh", "-c",
            command]
    started = time.monotonic()
    try:
        done = subprocess.run(argv, cwd=where, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=max(1.0, float(timeout_s)))
    except subprocess.TimeoutExpired as exc:
        # The timeout kills the runner, which then cannot end what it started.
        seal_reaper.reap(where)
        return CheckRun(None, _text(exc.output), time.monotonic() - started)
    output = _text(done.stdout)
    if done.returncode == SEAL_FAILED and seal.FAILURE in output:
        raise seal.SealError(output.strip().splitlines()[-1][:500])
    return CheckRun(done.returncode, output, time.monotonic() - started)


def _text(data: bytes | str | None) -> str:
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else (data or "")
    return text[-OUTPUT_CHARS:]
