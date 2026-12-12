"""A built mode's inputs, copied into its run before anything runs (INPUTS).

d1_m3_1130_0941 ran the person's reproducer on the person's own folder: its op had the
original path (the ``target`` knob, and the ``target_snapshot_of`` fact) as well as the
run's copy, and used the original. A mode create built now never sees the original:

- Its package declares which knobs are the person's inputs, as a module-level ``INPUTS``
  tuple in its ``__init__.py`` beside ``PACKAGE`` (``INPUTS = ("repo_path",
  "defect_report_path")``; ``()`` for a mode that takes none). create's builder writes it,
  and the structure check requires it of a new package (`problems`).
- At the run's start, on both runtimes (`Mode.run`, `dsh_runtime.evaluate_on_dsh`,
  `interactive.prepare`, through `run_confine.copy_inputs` and this module's
  ``refactory.run_inputs`` entry point), each declared input of a confined run (`run_confine`) is
  copied into ``<run>/inputs/<knob>`` (a file keeps its name inside that folder), and the
  knob is pointed at the copy for the whole run: every op, gate and prompt sees the copy.
- ``target``, the repository a `repo_change` mode changes, is not copied twice: the run
  already snapshots or clones it into ``<run>/target-snapshot/<name>`` (C31, C40), so the
  knob points there, and `repo_change` reads the original from this module (`original`).
- The originals are kept outside the run (`run_confine.inputs_store`, under refactory's
  own home), which every confined command finds empty and the run fence refuses, and used
  only for delivery and by `repo_change`'s snapshot. ``<run>/.refactory/inputs.json`` says
  only what was done with each input and where its copy is.

A person may let a mode use an input where it is: ``REFACTORY_INPUTS_IN_PLACE`` lists the
knobs (comma-separated), and `repo_change`'s ``branch_in_target`` does so for ``target``.
Each choice is recorded. An input bigger than `LARGE_FILES` or `LARGE_BYTES` is still
copied, and a run warning says how long it took and how to skip it. A package without
``INPUTS`` (one built before it) is run as before, with a warning.

An input's value may be the input itself (text given inline) and not a path to it. A value
that names nothing that exists is left as it is, and so is text no path lookup can take
(`_named`); a path the run cannot look at still stops the run.
"""

from __future__ import annotations

import ast
import errno
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

#: Where the copies go, under the run.
FOLDER = "inputs"
#: The originals and what was done with each input, for delivery and a redo.
RECORD = Path(".refactory") / "inputs.json"
#: The knobs a person lets a mode use where they are, comma-separated.
IN_PLACE = "REFACTORY_INPUTS_IN_PLACE"
#: The module-level name a package declares its input knobs in.
NAME = "INPUTS"
#: Above these an input's copy is reported with its cost.
LARGE_FILES = 5000
LARGE_BYTES = 200 * 1024 * 1024
#: The longest a file name may be, in bytes, on the file systems a run meets.
NAME_MAX = 255
#: The knob `repo_change` snapshots or clones itself.
TARGET = "target"


# ── what a package declares ───────────────────────────────────────────────────

def read(init: Path) -> tuple[str, ...] | None:
    """``INPUTS`` as a package's ``__init__.py`` writes it, read without importing it; None
    when it declares none. Raises ValueError for one that is not a tuple or list of names."""
    try:
        tree = ast.parse(Path(init).read_text())
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) and node.value else [])
        if not any(isinstance(target, ast.Name) and target.id == NAME for target in targets):
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError as error:
            raise ValueError(f"{NAME} must be a literal tuple of knob names") from error
        if not isinstance(value, (tuple, list)) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{NAME} must be a tuple of knob names, got {value!r}")
        return tuple(value)
    return None


def problems(root: Path, *, modes: dict[str, list[str]] | None, requires_input: tuple[str, ...],
             required: bool) -> list[str]:
    """What is wrong with a package's ``INPUTS``, for the structure check: missing (refused for
    a new package, else a warning), naming no knob of its modes, or leaving out an input the
    brief declares."""
    hint = (f"declare {NAME} in __init__.py beside PACKAGE: a tuple of the knobs that name the "
            f"person's inputs (files or folders it reads), e.g. {NAME} = (\"repo_path\",); "
            f"{NAME} = () for a mode that takes none. The run copies each into the run folder "
            "and points the knob at the copy, so the mode never touches the person's original")
    try:
        declared = read(Path(root) / "__init__.py")
    except ValueError as error:
        return [f"{error}: {hint}"]
    if declared is None:
        if required:
            return [f"the package declares no {NAME}: {hint}"]
        from refactory_dsh import target_guard
        target_guard.warn(f"the package declares no {NAME} (non-blocking for a revision): {hint}")
        return []
    found: list[str] = []
    knobs = {knob for names in (modes or {}).values() for knob in names}
    if modes:
        unknown = [name for name in declared if name not in knobs]
        if unknown:
            found.append(f"{NAME} names {', '.join(unknown)}, which no mode declares as a knob: {hint}")
    missing = [name for name in requires_input if name in knobs and name not in declared]
    if missing:
        found.append(f"{NAME} leaves out {', '.join(missing)}, which the brief declares as input: {hint}")
    return found


def declared(mode: Any) -> tuple[str, ...] | None:
    """The ``INPUTS`` of the package a mode comes from, or None (no package, or none declared)."""
    from refactory_dsh.run_confine import package_root

    package, root = package_root(mode)
    if not package:
        return None
    module = sys.modules.get(f"refactory_packages.{package}")
    found = getattr(module, NAME, None) if module is not None else None
    if found is None and root is not None:
        try:
            return read(root / "__init__.py")
        except ValueError:
            return None
    return tuple(found) if isinstance(found, (tuple, list)) else None


# ── the run start ─────────────────────────────────────────────────────────────

def _record(workdir: Path) -> dict[str, Any]:
    try:
        found = json.loads((Path(workdir) / RECORD).read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


ORIGINALS = Path(".refactory") / "inputs-originals.json"


def _store(workdir: Path) -> Path:
    """Where the run's originals are kept: inside the run, so a confined agent can write it."""
    return Path(workdir) / ORIGINALS


def _legacy_store(workdir: Path) -> Path:
    """The global store from before originals moved per-run; read-only fallback."""
    import hashlib

    from refactory_dsh.run_confine import inputs_store

    key = hashlib.sha256(str(Path(workdir).resolve()).encode()).hexdigest()[:24]
    return inputs_store() / f"{key}.json"


def _originals(workdir: Path) -> dict[str, str]:
    path = _store(workdir)
    if not path.exists():
        path = _legacy_store(workdir)
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in (found.get("originals") or {}).items()} if isinstance(found, dict) else {}


def original(workdir: Path | str, name: str) -> str | None:
    """The person's own value of the input ``name`` of the run ``workdir`` (or a folder in
    it), for delivery and for `repo_change`'s snapshot; None when the run copied none."""
    here = Path(workdir).resolve()
    for folder in (here, *here.parents):
        if (folder / RECORD).is_file():
            return _originals(folder).get(name)
    return None


def _truthy(value: Any) -> bool:
    return value not in (False, 0, "0", "false", "False", "", None)


def _size(path: Path) -> tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    files = size = 0
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d != ".factory"]
        for filename in filenames:
            files += 1
            try:
                size += (Path(dirpath) / filename).stat().st_size
            except OSError:
                pass
    return files, size


def _copy(source: Path, dest: Path, workdir: Path) -> Path:
    """Copy one input into ``dest`` (a folder for it); the copy's path."""
    from refactory_dsh import input_guard

    if dest.exists():
        input_guard._make_writable(dest)
        shutil.rmtree(dest)
    if source.is_dir():
        input_guard.copy_folder(source, dest, run_dir=workdir)
        return dest
    dest.mkdir(parents=True)
    shutil.copy2(source, dest / source.name)
    input_guard._make_writable(dest / source.name)
    return dest / source.name


def _named(value: str, project: Path) -> Path | None:
    """The existing file or folder an input's value names, or None: nothing is there, or
    the value is text and no path at all (an input may be given inline).

    The rule leans one way: a real path read as text would leave the knob on the person's
    own file, uncopied, so only what cannot be a path is text. Nothing is there
    (``ENOENT``, ``ENOTDIR``); or the lookup cannot take the value and the value shows why:
    ``ENAMETOOLONG`` on a value with a part longer than a file name may be or with a line
    break, or a null byte in a value that names nothing with it taken out. Every other
    failure to look at the path (``EACCES``, a symlink loop, an I/O error) is a path the
    run cannot read, and raises. The path is looked at with ``os.stat``, never
    ``Path.exists``, which answers False for some of those on newer Pythons."""
    try:
        given = Path(value).expanduser()
    except RuntimeError:
        # No home folder for the ``~name`` it starts with: the name is taken as written,
        # so a folder really called that is still found.
        given = Path(value)
    try:
        source = (given if given.is_absolute() else project / given).resolve()
        os.stat(source)
        return source
    except (FileNotFoundError, NotADirectoryError):
        return None
    except ValueError:
        without = value.replace("\0", "")
        if without == value or (without.strip() and _named(without, project) is not None):
            raise
        return None
    except OSError as error:
        if error.errno == errno.ENAMETOOLONG and _longer_than_a_path(value):
            return None
        raise


def _longer_than_a_path(value: str) -> bool:
    """Whether ``value`` shows it is text and not a path that is merely too long: it has
    a line break, or one part between slashes longer than any file name (255 bytes)."""
    return "\n" in value or any(len(part.encode("utf-8", "surrogateescape")) > NAME_MAX
                                for part in value.split("/"))


#: The packages already told they declare no ``INPUTS`` (`rewrite`), for this process and
#: its children.
_TOLD = "REFACTORY_NO_INPUTS_TOLD"


def rewrite(workdir: Path, mode: Any, values: dict[str, Any], *,
            project: Path | None = None) -> dict[str, Any]:
    """``values`` (the run's knob values) with each declared input pointed at the run's own
    copy, made here; unchanged for a run that is not confined or a mode that declares no
    ``INPUTS``. A redo of the same run keeps the copies it made."""
    from refactory_dsh import run_confine, target_guard
    from refactory_dsh.paths import project_for_nodes

    workdir = Path(workdir).resolve()
    confined = run_confine.find(workdir)
    if confined is None or confined.run != workdir:
        return values
    names = declared(mode)
    if names is None:
        # Said once for a package, not once for each inner run of a search: this process
        # and the ones it starts (a search's candidates) carry who has been told.
        who = confined.package or "this mode"
        told = [name for name in os.environ.get(_TOLD, "").split(os.pathsep) if name]
        if who not in told:
            os.environ[_TOLD] = os.pathsep.join([*told, who])
            target_guard.warn(f"{who} declares no {NAME}, so its inputs are "
                              "not copied into the run: it may change the person's own files. Rebuild it "
                              "with create, or edit it to declare them")
        return values
    project = Path(project or project_for_nodes()).expanduser().resolve()
    in_place = {name.strip() for name in os.environ.get(IN_PLACE, "").split(",") if name.strip()}
    record = _record(workdir)
    originals = _originals(workdir)
    values = dict(values)
    for name in names:
        value = values.get(name)
        if name in record and record[name].get("copy"):
            if record[name].get("how") not in ("in place", "repo_change"):
                values[name] = record[name]["copy"]
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        source = _named(value, project)
        if source is None:
            continue
        if name in in_place or (name == TARGET and _truthy(values.get("branch_in_target"))):
            record[name] = {"copy": str(source), "how": "in place",
                            "why": f"{IN_PLACE}" if name in in_place else "branch_in_target"}
            originals[name] = str(source)
            target_guard.warn(f"the input {name} is used where it is, {source}, as asked: the mode "
                              "may change it")
            continue
        if name == TARGET and "branch_in_target" in values:
            # repo_change's own target: its snapshot or clone is the run's copy (C31, C40).
            # _open_worktree creates the clone/snapshot at run time; the knob keeps the
            # original path because the clone does not exist yet at rewrite time.
            from refactory_dsh.target_snapshot import SNAPSHOTS
            copy = workdir / SNAPSHOTS / (source.name or "folder")
            record[name] = {"copy": str(copy), "how": "repo_change"}
            originals[name] = str(source)
            continue
        started = time.monotonic()
        files, size = _size(source)
        copy = _copy(source, workdir / FOLDER / name, workdir)
        took = time.monotonic() - started
        record[name] = {"copy": str(copy), "how": "copied",
                        "files": files, "bytes": size, "seconds": round(took, 3)}
        originals[name] = str(source)
        values[name] = str(copy)
        if files > LARGE_FILES or size > LARGE_BYTES:
            target_guard.warn(f"the input {name} ({files} files, {size // (1024 * 1024)} MB) was copied "
                              f"into the run in {took:.1f}s; set {IN_PLACE}={name} to let the mode use "
                              "it where it is instead")
    path = workdir / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    store = _store(workdir)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"run": str(workdir), "originals": originals}, indent=2) + "\n")
    return values


def copy_changes(workdir: Path, before: dict[str, str]) -> list[str]:
    """What a run wrote into its own copies of its inputs (`<run>/inputs/`), against
    ``before``, the protected copies it was handed (`input_guard.snapshot_copies` of its
    ``input-copies``, which it copied from). create's self-check refuses such a write as it
    refuses one into ``input-copies`` (C33): a mode never writes into its inputs, though the
    person's are safe now."""
    from refactory_dsh import input_guard

    copied = {name: entry for name, entry in _record(Path(workdir)).items()
              if isinstance(entry, dict) and entry.get("how") == "copied"}
    if not copied:
        return []
    # Only an input it was handed a protected copy of: that copy is what its own began as.
    handed = {key.split("/", 1)[0] for key in before}
    copied = {name: entry for name, entry in copied.items() if f"knob-{name}" in handed}
    was = {key: value for key, value in before.items()
           if key.split("/", 1)[0] in {f"knob-{name}" for name in copied}}
    now: dict[str, str] = {}
    for name in copied:
        for key, value in input_guard.snapshot_copies(Path(workdir) / FOLDER / name).items():
            now[f"knob-{name}/{key}"] = value
    return input_guard.copy_changes(was, now)


def snapshot_working(workdir: Path) -> dict[str, str]:
    """Snapshot ``inputs/`` in knob-style keys (``knob-<name>/…``).

    Used as a baseline after a ``prepare`` callback has modified working copies,
    so that only sandbox-caused writes are detected by `copy_changes`.
    """
    from refactory_dsh import input_guard

    result: dict[str, str] = {}
    for name, entry in _record(workdir).items():
        if not (isinstance(entry, dict) and entry.get("how") == "copied"):
            continue
        folder = Path(workdir) / FOLDER / name
        if folder.is_dir():
            for key, value in input_guard.snapshot_copies(folder).items():
                result[f"knob-{name}/{key}"] = value
    return result
