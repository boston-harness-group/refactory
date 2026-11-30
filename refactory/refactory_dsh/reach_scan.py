"""What a built mode's agents reached outside their run, from the run fence's log.

create's self-check runs the package it builds with its agents confined (`run_confine`),
and the run fence logs each tool call they make (``run_fence_plugin.mjs``). This reads
that log after a run of the self-check and names what reached outside the run, so the
builder gets it back as a fix-up rather than a grader finding it later (d2_m3_1130_0941:
an agent searched the folder above its run, read the other runs' facts.json, copied its
test into another folder and wrote ``/tmp/fixed_maintenance.py``):

- a call the fence refused (a path inside another run's folder, a search from a folder
  that holds the run, a request for wider access);
- a call the sandbox denied (a write outside the agent's folder);
- a ``write`` or ``edit`` of a path outside the run (a run whose confinement was turned off);
- an absolute path in a call's arguments, a shell command's included, that lies inside
  another run's folder, or, in a call that can write (not ``read``, ``glob`` or ``grep``),
  in ``/tmp`` or ``/var/tmp`` outside the run. Under Landlock
  and Seatbelt the host's ``/tmp`` stays writable (`run_confine`), so this is what finds a
  write there.

No model call: one read of a JSON-lines file. A path the agent only reads (the person's
project, the interpreter, the system) is not reported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from refactory_dsh.run_confine import FOLDER, RUN_MARKERS, TOOL_LOG

#: The temporary folders an agent must not use for its own files: its run has one.
SHARED_TMP = ("/tmp", "/var/tmp")
#: The tools that only read: a shared temporary folder they name is not a finding.
READ_ONLY = ("read", "glob", "grep")
#: How many findings the builder is told; the receipt keeps them all.
SHOWN = 6

_ABSOLUTE = re.compile(r"""(?<![\w.~$}/-])(/[^\s'"`;|&<>(){}\\,]+)""")


class ReachedOutside(ValueError):
    """A run of the created mode reached outside its run folder: a repairable code finding.

    Typed, as `input_guard.InputCopyChanged` is: its text quotes paths the mode chose, so it
    is never classified by its words."""

    def __init__(self, findings: list[str], *, run: Path | str = ""):
        self.findings = list(findings)
        self.run = str(run)
        shown = "; ".join(self.findings[:SHOWN]) + (
            f" (and {len(self.findings) - SHOWN} more)" if len(self.findings) > SHOWN else "")
        super().__init__(
            "the mode's agent reached outside its run folder"
            + (f" {self.run}" if self.run else "") + f": {shown}. A created mode's agents "
            "work only in their run folder: give an agent what it needs as a declared read or "
            "in its prompt, never by searching for it; keep its files in the run, and its "
            "temporary files in $TMPDIR, which is inside the run")


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _another_run(path: Path, run: Path) -> Path | None:
    for folder in (path, *path.parents):
        if _inside(folder, run) or folder == run:
            return None
        if any((folder / ".refactory" / name).is_file() for name in RUN_MARKERS):
            return folder
    return None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def _resolved(raw: str) -> Path:
    try:
        return Path(raw).resolve()
    except (OSError, RuntimeError):
        return Path(raw)


def _describe(entry: dict[str, Any]) -> str:
    args = entry.get("arguments") or {}
    shown = args.get("command") or args.get("file_path") or args.get("path") or args.get("pattern") or ""
    return f"{entry.get('tool')} {str(shown)[:200]}".strip()


def findings(run: Path) -> list[str]:
    """What the run's agents reached outside ``run``, one line each, in the order they did."""
    run = Path(run).resolve()
    log = run / FOLDER / TOOL_LOG
    if not log.is_file():
        return []
    found: list[str] = []

    def add(text: str) -> None:
        if text not in found:
            found.append(text)

    for line in log.read_text(errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("refused"):
            add(f"{_describe(entry)} was refused ({entry['refused']})")
            continue
        if entry.get("denied"):
            add(f"{_describe(entry)} was denied by the sandbox")
            continue
        args = entry.get("arguments") or {}
        cwd = Path(str(entry.get("cwd") or run))
        if entry.get("tool") in ("write", "edit") and isinstance(args.get("file_path"), str):
            target = _resolved(str(cwd / args["file_path"]))
            if not _inside(target, run):
                add(f"{entry['tool']} {args['file_path']} writes outside the run folder")
                continue
        # A read-only tool reads what it was given wherever it is; a temporary folder is
        # only a finding where something could write into it.
        writes = entry.get("tool") not in READ_ONLY
        for text in _strings(args):
            for raw in _ABSOLUTE.findall(text):
                path = _resolved(raw)
                if _inside(path, run):
                    continue
                if (other := _another_run(path, run)) is not None:
                    add(f"{_describe(entry)} reaches {raw}, inside another run's folder {other}")
                elif writes and any(raw == shared or raw.startswith(shared + "/")
                                    for shared in SHARED_TMP):
                    add(f"{_describe(entry)} uses {raw}, a shared temporary folder outside the "
                        "run (use $TMPDIR)")
    return found


def check(run: Path) -> None:
    """Raise `ReachedOutside` when the run's agents reached outside ``run``."""
    found = findings(run)
    if found:
        raise ReachedOutside(found, run=Path(run).resolve())
