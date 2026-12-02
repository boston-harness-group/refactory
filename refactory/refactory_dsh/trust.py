"""Which projects' code refactory may run: the ones the person trusts.

A project's packages are Python (`.factory/packages/<name>/__init__.py` runs on import)
and its `refactory.workers.json` picks which programs run a model's work. Finding a
project by walking up from the working directory (`paths.find_project`) must therefore not
be enough to run it: a cloned repository would run its own code on `refactory list`.

A project is trusted when:

- it is named explicitly with ``REFACTORY_PROJECT``;
- it is this checkout;
- the person said so (`refactory trust`), or refactory's own create installed a package
  into it (`package_delivery.install_package`), which records it here.

The record is outside every project, in refactory's own folder (``TRUSTED`` under
`paths.refactory_home`), keyed by each project's real path, so a repository cannot trust
itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: The record of trusted projects, under refactory's home.
TRUSTED = "trusted-projects.json"


def _record() -> Path:
    from refactory_dsh.paths import refactory_home

    return refactory_home() / TRUSTED


def _real(path: Path) -> str:
    return str(Path(path).expanduser().resolve())


def trusted() -> list[str]:
    """Every project the person trusts, by real path."""
    try:
        found = json.loads(_record().read_text())
    except (OSError, ValueError):
        return []
    return [str(entry) for entry in found if isinstance(entry, str)] if isinstance(found, list) else []


def is_trusted(project: Path) -> bool:
    """Whether ``project``'s code may run: named by ``REFACTORY_PROJECT``, this checkout,
    or recorded as trusted."""
    from refactory_dsh.paths import REPO_ROOT

    real = _real(project)
    named = os.environ.get("REFACTORY_PROJECT")
    return any(_same(real, other) for other in (
        _real(REPO_ROOT), *([_real(Path(named))] if named else []), *trusted()))


def _same(one: str, other: str) -> bool:
    """Whether two real paths name one folder: by the filesystem when both exist, so two
    spellings of a folder on a case-insensitive disk (macOS) are the same one."""
    if one == other:
        return True
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def trust(project: Path) -> Path:
    """Record ``project`` as trusted, making its packages folder when it has none, and
    return its real path."""
    from refactory_dsh.paths import PROJECT_MARKER

    real = Path(_real(project))
    (real / PROJECT_MARKER).mkdir(parents=True, exist_ok=True)
    known = trusted()
    if not any(_same(str(real), other) for other in known):
        record = _record()
        record.parent.mkdir(parents=True, exist_ok=True)
        pending = record.with_name(f"{record.name}.{os.getpid()}.tmp")
        pending.write_text(json.dumps([*known, str(real)], indent=2) + "\n")
        pending.replace(record)
    return real


def advice(project: Path) -> str:
    """The one line that says a found project is not trusted, and how to trust it."""
    return (f"refactory: {project} has packages but is not trusted, so none of its code runs; "
            f"to use them, run `refactory trust {project}` (or set REFACTORY_PROJECT={project})")
