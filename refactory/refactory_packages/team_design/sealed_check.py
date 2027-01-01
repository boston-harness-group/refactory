"""A test command run sealed in a folder: its exit status, its output and its time.

The team's grader (``grader.py``) runs a design run's test command in a fresh clone of each
candidate (``store.clone``) through the core's block for a sealed command
(``refactory_dsh.sealed_command``): under the seal every sealed step's commands run under,
and under the same cap on the whole of what it starts (memory, swap, processes), so a
candidate's tests cannot read the run's records, reach anything else, or take the
machine's memory, as a build session cannot. This module has one job: what that command
is for a test command.

The command is ``/bin/sh -c <command>`` in the folder, with Python's user site off
(``ENV``): the seal makes the folder HOME, where a candidate's ``.pth`` file or
``usercustomize.py`` in the user site would run at every Python's start, before the op's
runner (``reports.py``) binds anything. Its output is kept to its last ``OUTPUT_CHARS``;
the rest -- the merged output, the timeout and its reaping, a seal that cannot be set up
(``seal.SealError``) -- is ``sealed_command.run``'s.
"""

from __future__ import annotations

from pathlib import Path

from refactory_dsh import sealed_command

#: The characters of a command's output kept: its last ones, where test runners put their
#: summaries.
OUTPUT_CHARS = 400_000
#: What the command's environment adds to the seal's (see the module docstring).
ENV = ("PYTHONNOUSERSITE=1",)
#: A sealed run of a command: its exit status (``None`` when it ran over its time), its
#: output, its seconds and how its whole was capped.
CheckRun = sealed_command.SealedRun


def run(folder: Path, command: str, *, timeout_s: float) -> CheckRun:
    """``command`` run sealed in ``folder`` (see the module docstring)."""
    return sealed_command.run(folder, ["/usr/bin/env", *ENV, "/bin/sh", "-c", command],
                              timeout_s=timeout_s, output_chars=OUTPUT_CHARS)
