"""A build session's folder: the knob files in, the changed values out.

A build is an agent session (akashgit/refactory#6) that works in a folder of its own, and
this module makes that folder and reads it back. It has one job: the files. The session
itself -- its request, its seal, its call -- is ``build.py``'s, ``mode_state.py``'s and the
engine's.

**What goes in** (``materialise``). A fresh folder in the system's temporary directory
(``tempfile.mkdtemp``, prefix ``PREFIX``), never inside the run's directory, holding only:

- one file per knob the team may edit, named for the knob (``<knob>.txt`` for a ``str``
  knob, ``<knob>.py`` for a ``code`` one: ``EXTENSIONS``), holding the parent's value
  byte-exact as UTF-8 (a missing value is an empty file);
- the texts the caller gives (``notes``: the task, ``TASK_FILE``, and the parent's train
  items in full, ``ITEMS_FILE``), which the caller makes from train records only;
- for a crossover, the second parent's knob files under ``OTHER``, file for file;
- the files the run's Task gives a build (``task_files``, `problem.task_files`: a problem
  file's FILES, the instances a program is graded on), under ``TASK_FILES``, each read
  only: task material the session reads, never a knob.

No path into the run, no val or test item, no score but the train ones the caller's
texts hold: what the session can read is what this module wrote, and its seal
(``mode_state.KnobWorkspace.session``) lets its shell read nothing else.

**What comes out** (``read_back``). The knob files at the folder's top, each read as it
is, byte-exact, never repaired:

- a file whose bytes are the ones written: no edit for its knob;
- a changed one: its whole text is the knob's new value (``ReadBack.changed``);
- a file removed, replaced by a link or a folder, larger than ``MAX_VALUE_BYTES``, or not
  UTF-8 text: the build is refused, each reason said (``ReadBack.refusals``); a link is
  never followed, so a session cannot point a knob file at something outside its folder.

Anything else the session wrote -- a new file, an edit to ``OTHER``'s files, to the
notes or to the task files -- is ignored and named (``ReadBack.ignored``, at most
``IGNORED_SHOWN``), except refactory's own folder inside it (`workspace.OWN`, where the
session's DSH home lives).
``remove`` deletes the folder; ``opened`` makes one and always deletes it.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from refactory_dsh.workspace import OWN

#: The temporary folder's name prefix.
PREFIX = "refactory-team-build-"
#: The task, and the parent's train items in full.
TASK_FILE = "TASK.md"
ITEMS_FILE = "train_items.md"
#: Where a crossover's second parent's knob files go.
OTHER = "parent_b"
#: Where the files the run's Task gives a build go, each read only.
TASK_FILES = "task_files"
#: A knob file's extension by the knob's kind.
EXTENSIONS = {"str": ".txt", "code": ".py"}
#: The largest knob value read back: far above any prompt or code a knob holds (a long
#: instruction is tens of kilobytes), so only a runaway file -- a log or a dataset written
#: into a knob file -- is refused.
MAX_VALUE_BYTES = 256 * 1024
#: The ignored files a read-back names, at most.
IGNORED_SHOWN = 50

#: A knob name that is a plain file name on every platform.
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")
#: Names a knob file may not take, compared case-insensitively.
_RESERVED = {TASK_FILE.lower(), ITEMS_FILE.lower(), OTHER.lower(), TASK_FILES.lower(),
             OWN.lower()}


@dataclass(frozen=True)
class Workdir:
    """A materialised folder: its ``path``, each knob's file name (``files``, in knob
    order) and the bytes of every file written, by path relative to it (``written``)."""

    path: Path
    files: dict[str, str]
    written: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class ReadBack:
    """What a session left: the knobs whose files it changed, with their new values (in
    knob order); why the build is refused, if it is; the other files it wrote."""

    changed: dict[str, str]
    refusals: list[str]
    ignored: list[str]


def file_names(state: Mapping[str, Any], knobs: Sequence[str]) -> dict[str, str]:
    """Each of ``knobs``' file name: the knob's name and its kind's extension. A
    ``ValueError`` saying which when a knob is not a ``str`` or ``code`` knob, its name is
    not a plain file name, or two names (or a name and the folder's own files) are the
    same on a case-insensitive file system."""
    entries = state.get("knobs") or {}
    names: dict[str, str] = {}
    seen: dict[str, str] = {}
    for knob in knobs:
        kind = ((entries.get(knob) or {}).get("spec") or {}).get("kind")
        if kind not in EXTENSIONS:
            raise ValueError(f"knob {knob!r} is {kind or 'not declared'}; a build session edits "
                             f"{' or '.join(EXTENSIONS)} knobs only")
        if not _NAME.fullmatch(knob) or knob.lower() in _RESERVED:
            raise ValueError(f"knob {knob!r} cannot name a file in a build session's folder: "
                             "a knob file is named for its knob, which must be letters, digits, "
                             f"'_', '.' or '-', and none of {sorted(_RESERVED)}")
        name = knob + EXTENSIONS[kind]
        if name.lower() in seen or name.lower() in _RESERVED:
            raise ValueError(f"knobs {seen.get(name.lower(), name)!r} and {knob!r} would share "
                             f"the file {name!r} in a build session's folder")
        seen[name.lower()] = knob
        names[knob] = name
    return names


def materialise(state: Mapping[str, Any], knobs: Sequence[str], *,
                notes: Mapping[str, str] | None = None,
                other: Mapping[str, Any] | None = None,
                task_files: Mapping[str, bytes] | None = None) -> Workdir:
    """A fresh folder outside the run holding ``knobs``' files with their values in
    ``state``, the ``notes`` (file name to text), given ``other`` (a second parent's
    state) its knob files under ``OTHER``, and the ``task_files`` (file name to bytes)
    under ``TASK_FILES``, each read only. Removed again if writing it fails."""
    files = file_names(state, knobs)
    for name in notes or {}:
        if name.lower() in {f.lower() for f in files.values()} or not _NAME.fullmatch(name):
            raise ValueError(f"a build session's note {name!r} is no plain file name of its own")
    for name in task_files or {}:
        if not _NAME.fullmatch(name):
            raise ValueError(f"a task file {name!r} is no plain file name")
    path = Path(tempfile.mkdtemp(prefix=PREFIX)).resolve()
    written: dict[str, bytes] = {}
    try:
        for knob, name in files.items():
            written[name] = _write(path / name, _value(state, knob))
        for name, text in (notes or {}).items():
            written[name] = _write(path / name, text)
        if other is not None:
            (path / OTHER).mkdir()
            for knob, name in files.items():
                written[f"{OTHER}/{name}"] = _write(path / OTHER / name, _value(other, knob))
        if task_files:
            (path / TASK_FILES).mkdir()
            for name, data in task_files.items():
                (path / TASK_FILES / name).write_bytes(data)
                (path / TASK_FILES / name).chmod(0o444)
                written[f"{TASK_FILES}/{name}"] = data
    except BaseException:
        shutil.rmtree(path, ignore_errors=True)
        raise
    return Workdir(path=path, files=files, written=written)


def read_back(workdir: Workdir) -> ReadBack:
    """What the session left in ``workdir`` (see the module docstring)."""
    changed: dict[str, str] = {}
    refusals: list[str] = []
    for knob, name in workdir.files.items():
        data, refusal = _read(workdir.path / name, name, knob)
        if refusal:
            refusals.append(refusal)
        elif data != workdir.written[name]:
            changed[knob] = data.decode("utf-8")
    return ReadBack(changed=changed, refusals=refusals, ignored=_ignored(workdir))


def remove(workdir: Workdir) -> None:
    shutil.rmtree(workdir.path, ignore_errors=True)


@contextmanager
def opened(state: Mapping[str, Any], knobs: Sequence[str], *,
           notes: Mapping[str, str] | None = None,
           other: Mapping[str, Any] | None = None,
           task_files: Mapping[str, bytes] | None = None) -> Iterator[Workdir]:
    """``materialise``, removed when the block ends, however it ends."""
    workdir = materialise(state, knobs, notes=notes, other=other, task_files=task_files)
    try:
        yield workdir
    finally:
        remove(workdir)


# ── helpers ───────────────────────────────────────────────────────────────


def _value(state: Mapping[str, Any], knob: str) -> str:
    value = ((state.get("knobs") or {}).get(knob) or {}).get("value")
    return "" if value is None else str(value)


def _write(path: Path, text: str) -> bytes:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return data


def _read(path: Path, name: str, knob: str) -> tuple[bytes, str]:
    """``path``'s bytes and "", or b"" and why the build is refused."""
    whose = f"`{name}`, the file of knob {knob},"
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return b"", (f"the session removed {whose} which a build leaves in place, changed or "
                     "not")
    if not stat.S_ISREG(info.st_mode):
        return b"", (f"the session replaced {whose} with a link or a folder; a knob's value "
                     "is a plain file, never followed")
    if info.st_size > MAX_VALUE_BYTES:
        return b"", (f"the session left {whose} holding {info.st_size:,} bytes; a knob's value "
                     f"is at most {MAX_VALUE_BYTES:,}")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        return b"", f"{whose} could not be read back: {exc.strerror or exc}"
    with os.fdopen(fd, "rb") as handle:
        data = handle.read(MAX_VALUE_BYTES + 1)
    if len(data) > MAX_VALUE_BYTES:
        return b"", (f"the session left {whose} holding more than {MAX_VALUE_BYTES:,} bytes; "
                     "a knob's value is at most that")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return b"", f"the session left {whose} not UTF-8 text ({exc.reason} at byte {exc.start})"
    return data, ""


def _ignored(workdir: Workdir) -> list[str]:
    """The files the session wrote besides the knob files, by relative path: new ones,
    and the notes and ``OTHER`` files it changed; refactory's own folder left out."""
    knob_files = set(workdir.files.values())
    found: list[str] = []
    for top, dirs, names in os.walk(workdir.path):
        here = Path(top).relative_to(workdir.path)
        if here == Path("."):
            dirs[:] = [d for d in dirs if d != OWN]
        dirs.sort()
        for name in sorted(names):
            rel = (here / name).as_posix()
            if rel in knob_files:
                continue
            if rel in workdir.written and _same(Path(top) / name, workdir.written[rel]):
                continue
            found.append(rel)
    if len(found) > IGNORED_SHOWN:
        found = found[:IGNORED_SHOWN] + [f"... and {len(found) - IGNORED_SHOWN} more"]
    return found


def _same(path: Path, data: bytes) -> bool:
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != len(data):
            return False
        return path.read_bytes() == data
    except OSError:
        return False
