"""What a command may read where only Landlock confines it (no bubblewrap, no user
namespaces): `run_shield.sh` asks this file, as a program, each time it starts a command.

Landlock grants folders and cannot take one back, so instead of ``/`` a command is granted
every entry of ``/`` and of each folder leading to a covered path, except the covered paths
themselves. That list is made when the command starts, not when its run is set up: the
shield's own arguments carry only the covered paths, which are the same for every run of a
mode, while what lies beside them (a shared ``/tmp``) changes from one moment to the next.

Standard library only, and no import of the rest of refactory: it runs once per command.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: The most entries of one folder granted one by one (a shared /tmp can hold tens of
#: thousands), and the most bytes the whole list may take on the launcher's command line.
PROC = Path("/proc")
GRANT_ENTRIES = 1000
GRANT_BYTES = 100_000


def with_real(paths: list[Path]) -> set[Path]:
    """``paths`` as written and as they resolve: a home behind a link is both."""
    both = set(paths)
    for path in paths:
        try:
            both.add(path.resolve())
        except (OSError, RuntimeError):
            pass
    return both


def read_grants(covered: list[str], opened: list[str] | None = None, *, homes: list[Path],
                package_envs: str | None = None) -> list[str]:
    """Every path to grant for reading so that all but ``covered`` can be read: each entry
    of ``/`` and of each folder leading to a covered path, except the covered paths, as
    written and as they resolve. Of the folder a home is in only the home is granted, never
    the homes beside it. A folder that cannot be listed grants nothing. A folder outside
    the homes with more than `GRANT_ENTRIES` entries is granted whole, covered paths and all,
    and named in ``opened`` so the caller can say so."""
    hidden = with_real([Path(text) for text in covered])
    own = with_real(list(homes))
    leads_to = {parent for path in (*hidden, *own) for parent in path.parents}
    # The folder each home is in (``/home``), but never a home or a folder inside one (a
    # smoke's HOME is its run folder, inside the person's own).
    above_home = {home.parent for home in own
                  if not any(home.parent == other or other in home.parent.parents for other in own)}
    above_home.discard(Path("/"))
    grants: list[str] = []

    def walk(folder: Path) -> None:
        try:
            found = sorted(folder.iterdir())
        except OSError:
            return
        if len(found) > GRANT_ENTRIES and not any(folder == home or home in folder.parents for home in own):
            grants.append(str(folder))
            if opened is not None:
                opened.append(str(folder))
            return
        for entry in found:
            try:
                real = entry.resolve()
            except (OSError, RuntimeError):
                continue
            if entry in hidden or real in hidden or "\n" in str(entry):
                continue
            if entry.is_symlink():
                # A link is granted as what it leads to: never one into a covered path's
                # folders (the real path is walked on its own), nor one to an open file of
                # the process that asks (``/dev/stdin``): that is no path Landlock can
                # take, and a command reaches its own open files without one.
                if (real not in leads_to and folder not in above_home and PROC not in real.parents
                        and not any(path in real.parents for path in hidden)):
                    grants.append(str(entry))
            elif entry in leads_to and entry.is_dir():
                walk(entry)
            elif folder not in above_home or entry in own:
                grants.append(str(entry))

    walk(Path("/"))
    if package_envs and package_envs not in grants and "\n" not in package_envs:
        grants.append(package_envs)
    return grants


def main(argv: list[str]) -> int:
    """``shield_grants.py COVERED PACKAGE_ENVS HOME...``: print the read grants, one a
    line. ``COVERED`` is colon-separated. Fails, printing nothing, when there are too many
    to hand to the launcher."""
    if len(argv) < 3:
        print("shield_grants: COVERED PACKAGE_ENVS HOME...", file=sys.stderr)
        return 2
    covered = [text for text in argv[1].split(":") if text]
    grants = read_grants(covered, homes=[Path(text) for text in argv[3:] if text],
                         package_envs=argv[2] or None)
    text = "\n".join(grants)
    if len(os.fsencode(text)) > GRANT_BYTES:
        print("shield_grants: too many readable paths to name one by one", file=sys.stderr)
        return 3
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
