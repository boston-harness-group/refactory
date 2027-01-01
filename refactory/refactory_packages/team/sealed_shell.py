"""The runner a build session's shell runs each command under: core's seal, with the
session's HOME and TMPDIR inside the folder's own ``.refactory/`` (`workspace.OWN`).

Core's seal (`seal.runner_command`) makes the folder it seals a command to that command's
HOME and TMPDIR. That suits a sealed step's scratch folder, whose outputs core collects by
name. A team build reads its folder back as a whole: a design build's clone as the change
it holds (``workspace.derive_emission``, ``team_design/git_workspace.py``), a knob build's
folder by naming every file it left beside the knob files (``workdir.read_back``). So a
temporary folder a project's tests make, or a tool's cache or dotfile, would be read back
as the build's work. Every one of those read-backs leaves out refactory's own folder at the
top (`workspace.OWN`: an emission never carries it, a clone's ``info/exclude`` names it,
``workdir`` skips it), which is where a single builder's clone keeps its HOME
(`clones.agent_environment`). So a session's runner is the seal's, followed by one step
inside the seal: HOME is ``.refactory/home``, with the tools' caches under it as core puts
a clone agent's (`workspace.cache_environment`), and TMPDIR is ``.refactory/tmp``. Both
are made before each command runs (a session may remove them, as ``git clean -fdx``
does), and a command whose folders cannot be made does not run, and says why.

The step is the command the seal runs: it follows the seal's own arguments as ``--``, a
command and its arguments, and DSH appends its sandbox profile's arguments (which the
seal ignores), ``--`` and the command (`seal.runner_command`). So it skips to that ``--``
as the seal does, and a runner given no command refuses as the seal's does
(``refactory-seal:``, exit 97). This module has one job: that runner.
"""

from __future__ import annotations

import os
from pathlib import Path

from refactory_dsh import seal
from refactory_dsh.workspace import OWN, cache_environment

#: Where, in the folder, a session's HOME and TMPDIR are.
HOME = Path(OWN) / "home"
TMP = Path(OWN) / "tmp"

#: The command the seal runs (``/bin/sh -c``, in the seal, with the environment
#: `environment` gives): it makes HOME and TMPDIR, then runs what follows DSH's ``--``.
_MAKE_THEN_RUN = (
    'mkdir -p -- "$HOME" "$TMPDIR" || { echo "refactory: this shell keeps its HOME and '
    'TMPDIR in .refactory/home and .refactory/tmp, which could not be made (.refactory must '
    'be a folder), so the command did not run" >&2; exit 1; }; '
    'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done; '
    '[ "$1" = "--" ] || { echo "refactory-seal: no command" >&2; exit 97; }; shift; '
    'exec "$@"')


def environment(folder: Path) -> dict[str, str]:
    """What a session sealed to ``folder`` runs each command with beside the seal's own
    environment: HOME and TMPDIR inside its ``.refactory/``, and the tools' caches under that
    HOME (`workspace.cache_environment`; one it unsets is unset by the seal already)."""
    where = Path(os.path.realpath(folder))
    home = where / HOME
    caches = {name: value for name, value in cache_environment(home).items() if value is not None}
    return {"HOME": str(home), "TMPDIR": str(where / TMP), **caches}


def runner(folder: Path) -> list[str]:
    """The runner DSH puts in front of each command of a build session sealed to ``folder``
    (see the module docstring); a `seal.SealError` when the seal cannot be made for it."""
    return [*seal.runner_command(Path(folder)), "--", "/usr/bin/env",
            *(f"{name}={value}" for name, value in environment(folder).items()),
            "/bin/sh", "-c", _MAKE_THEN_RUN, "refactory-seal-home"]
