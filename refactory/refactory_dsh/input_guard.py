"""Declared-input protection for create-mode smoke runs (C18).

The smoke must never alter the person's real files. This module resolves,
baselines, copies, and checks declared inputs — the same code paths for knob
inputs and data-node sources — so that ``smoke()`` runs on copies and any
modification of the originals is caught.

``resolve`` → ``baseline`` → ``copy`` → (run the smoke) → ``check``

The baseline is written once per run (at ``<ctx.workdir>/input-baseline.json``),
not per attempt, so a mode that rewrites the original with the same content
does not pass its retry.  Copies go per attempt under ``<attempt>/input-copies/``.

A check that runs beside other work that may touch the same input (the build loop's
package check runs beside the reviews, `package_check`) takes its own baseline for
each window instead (`window_baseline`, then ``check(..., at=...)``): a write made
before the window began is not blamed on it. What the run already found stays
blamed the run's way: a damaged file keeps its original record in the window's
baseline, so writing it again, even with the same content, is caught as repeated.
Windows overlap, and one may open only after another's run wrote: what it finds then is
not the person's file (`check` goes by the attempt's earliest window).

The copies are checked too (C33, `snapshot_copies` before the run, `copy_changes` after):
a write into them, ``.git`` included, is a write the mode would make into the person's
folder in real use (`InputCopyChanged`).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class InputCopyFailed(RuntimeError):
    """The person's input could not be copied for a protected run (C18).

    Not the created mode's defect, so it is never sent to repair, and its text quotes
    the person's paths, so it is never classified by its words.
    """


class InputChanged(ValueError):
    """The smoke run modified the person's input files (C18)."""

    def __init__(
        self, changes: list[str], *,
        receipt: dict[str, Any] | None = None,
        repeated: bool = False,
    ):
        self.changes = changes
        self.receipt = receipt or {}
        self.repeated = repeated
        summary = "; ".join(changes[:5])
        if len(changes) > 5:
            summary += f" (and {len(changes) - 5} more)"
        if repeated:
            super().__init__(
                f"the created mode wrote into your input again after a fix: {summary}; "
                f"{what_to_do(changes)}"
            )
        else:
            super().__init__(f"input folder was modified: {summary}")


@dataclass(frozen=True)
class DeclaredInput:
    kind: str  # "knob" | "source"
    name: str
    path: Path
    source_format: str = ""


BASELINE_FILE = "input-baseline.json"
#: What the run's checks found, kept for the run's ending: ``history``, every change
#: in the order found, and ``seen``, each path still changed and the record it had
#: when last found (so the same damage is not blamed twice, and a new write is). For
#: each of those, ``original`` is the record it had before the damage (None: the mode
#: added it).
DAMAGE_FILE = "input-damage.json"
#: The changes a run made and undid while the check's windows were open: writes into the
#: input all the same, but the file is as the person had it, so nothing is to restore.
_UNDONE = ("added and removed again", "changed and put back")
_SKIP_NAMES = frozenset({".factory", ".git"})
#: What ``copy()`` leaves out. ``.git`` is copied (a mode that takes a repository needs
#: its history, branches and status) but not hashed: git rewrites its own files (the
#: index on any ``git status``), and the copy keeps those writes away from the person.
_COPY_SKIP_NAMES = frozenset({".factory", "__pycache__"})


def resolve(
    identifier: str,
    project: Path,
    described: dict[str, Any] | None,
    *,
    samples: dict[str, str] | None = None,
    declared: tuple[str, ...] = (),
    run_root: Path | None = None,
) -> list[DeclaredInput]:
    """Every declared input as (kind, name, resolved path).

    Covers ``brief.json`` inputs (by sample, else default), data-node sources from the
    describe payload, and any folder an undeclared knob defaults to that could be the
    person's input (c1_1129_2130: an undeclared ``target`` defaulted to the sample repo,
    and the smoke git-initialised it).
    """
    from refactory_dsh.empty_input import _as_path, _looks_like_input, _normal, _under

    samples = samples or {}
    values = dict((described or {}).get("values") or {})
    seen: set[str] = set()
    inputs: list[DeclaredInput] = []

    for name in dict.fromkeys(declared):
        value = samples.get(name) or values.get(name) or ""
        real = _as_path(value, project)
        if real is None:
            continue
        resolved = real.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="knob", name=name, path=resolved))

    # A folder an undeclared knob defaults to: the mode reads (and could change) it
    # though it never declared it as input. Only folders that could be the person's
    # input (`_looks_like_input`: under the project or home, not system, scratch or
    # run locations), never a cache, a path the graph writes or a folder too big to
    # copy per attempt. Files are left out (a settings file copied alone loses its
    # neighbours), and so are the person's own `--sample` values.
    writes = {_normal(w) for w in (described or {}).get("writes", ()) if _normal(w)}
    run_root = Path(run_root) if run_root is not None else Path(project) / ".factory"
    caches = _cache_roots()
    for name, value in values.items():
        if name in declared or name in samples or _normal(value) in writes:
            continue
        real = _as_path(value, project)
        if real is None or not real.is_dir():
            continue
        resolved = real.resolve()
        key = str(resolved)
        if (key in seen or ".factory" in resolved.parts or _under(resolved, caches)
                or not _looks_like_input(resolved, project=Path(project), run_root=run_root)):
            continue
        if not _small_enough(resolved):
            from refactory_dsh import target_guard
            target_guard.warn(
                f"the knob {name!r} defaults to {resolved}, which is not a declared input "
                f"and is too big to copy for every attempt, so this run does not protect it; "
                "declare it as an input to have it copied"
            )
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="knob", name=name, path=resolved))

    for node in (described or {}).get("data_nodes") or ():
        source_path = node.get("source_path")
        if not source_path or node.get("task_ref"):
            continue
        node_id = str(node["node"])
        source_format = str(node.get("source_format") or "directory")
        real = _as_path(source_path, project)
        if real is None:
            continue
        resolved = real.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        inputs.append(DeclaredInput(kind="source", name=node_id, path=resolved,
                                    source_format=source_format))

    return inputs


#: A folder an undeclared knob defaults to is copied for every attempt only below
#: these sizes; a bigger one is warned about and left unprotected.
_UNDECLARED_MAX_FILES = 5000
_UNDECLARED_MAX_BYTES = 200 * 1024 * 1024


def _cache_roots() -> tuple[Path, ...]:
    """Download and build caches: never input, often huge."""
    candidates = [Path.home() / ".cache"]
    for var in ("XDG_CACHE_HOME", "HF_HOME", "UV_CACHE_DIR", "PIP_CACHE_DIR"):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]))
    return tuple(sorted({c.resolve() for c in candidates if c.exists()}))


def _small_enough(folder: Path) -> bool:
    """Whether *folder* is under the copy limits; stops walking once over them.

    Follows folder links as ``copy()`` does (each real folder counted once), so a
    small folder linking to a big one is not taken for small."""
    files = size = 0
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = [d for d in dirnames if d not in _SKIP_NAMES]
        for filename in filenames:
            files += 1
            try:
                size += (Path(dirpath) / filename).stat().st_size  # copy() follows links
            except OSError:
                continue
            if files > _UNDECLARED_MAX_FILES or size > _UNDECLARED_MAX_BYTES:
                return False
    return True


def _hash_path(
    path: Path,
    *,
    skip_names: frozenset[str] = _SKIP_NAMES,
    run_dir: Path | None = None,
) -> dict[str, str]:
    """SHA-256 of every file under *path* (or of *path* itself).

    Skips ``.factory``, ``.git`` and the run folder. ``copy()`` skips the same
    entries except ``.git``, so the baseline never includes files that won't be copied.
    """
    hashes: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return hashes
    if path.is_file():
        record = _record(path)
        if record is not None:
            hashes[str(path)] = record
        return hashes
    root_resolved = path.resolve()
    run_resolved = run_dir.resolve() if run_dir is not None else None

    def _skip_dir(dirpath: str, entry: str) -> bool:
        if entry in skip_names:
            return True
        link = Path(dirpath) / entry
        if link.is_symlink() and _redundant_link(link, Path(os.path.realpath(dirpath)), root_resolved,
                                                 run_resolved, skip_names):
            # `copy()` skips the same links, so the baseline never holds files the
            # copies leave out.
            return True
        return _in_run((Path(dirpath) / entry).resolve(), root_resolved, run_resolved)

    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(path, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            # A symlink back into a folder already walked (a loop, or a second link to
            # the same folder): its files are hashed once, under the first path.
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = [d for d in dirnames if not _skip_dir(dirpath, d)]
        for name in filenames:
            full = Path(dirpath) / name
            record = _record(full)
            if record is not None:
                hashes[str(full)] = record
    return hashes


def _in_run(full: Path, root: Path, run: Path | None) -> bool:
    """Whether ``full`` (resolved) is the run's own, so a copy or hash of the input ``root``
    leaves it out: it lies in the run folder ``run``, reached from inside the input (the
    run folder in its input) or through a link from it (a ``latest-run`` link, which would
    copy the copy into itself). An input that is itself inside the run folder -- a
    protected copy the smoke made there, which a mode then snapshots -- is all input."""
    if run is None or not full.is_relative_to(run):
        return False
    return not (root != run and root.is_relative_to(run) and full.is_relative_to(root))


def _redundant_link(link: Path, here: Path, root: Path, run_resolved: Path | None = None,
                    skip_names: frozenset[str] = _SKIP_NAMES) -> bool:
    """A folder link that would walk forever or twice: back into one of its own
    ancestors, or to another folder of the same input that is walked and copied under
    its own path anyway. A link into a part of the input that is never walked (under
    ``.factory``, ``.git`` or the run folder) is followed: its files are input too."""
    target = link.resolve()
    if not target.is_dir():
        return False
    if here.is_relative_to(target):
        return True
    if not target.is_relative_to(root):
        return False
    if any(part in skip_names for part in target.relative_to(root).parts):
        return False
    return not _in_run(target, root, run_resolved)


def _record(path: Path) -> str | None:
    """``<sha256>@<mtime_ns>`` for a regular file; a dangling link records where it
    points and a FIFO, socket or device its kind (opening a FIFO would wait forever);
    None when the file cannot be read."""
    try:
        if path.is_symlink() and not path.exists():
            return "symlink:" + os.readlink(path)
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return f"special:{stat.S_IFMT(st.st_mode):o}"
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
        return f"{h.hexdigest()}@{st.st_mtime_ns}"
    except OSError:
        return None


def baseline(
    run_dir: Path,
    inputs: list[DeclaredInput],
    *,
    at: Path | None = None,
) -> dict[str, str]:
    """Hash the REAL paths once per run; later calls load the stored file.

    The baseline file lives at ``<run_dir>/input-baseline.json`` and stores
    both the resolved inputs and their hashes, so ``check(run_dir)`` can
    reconstruct the inputs without being passed them. ``at`` reads a window's
    baseline (`window_baseline`) from that folder instead.
    """
    bf = Path(at if at is not None else run_dir) / BASELINE_FILE
    if bf.is_file():
        stored = json.loads(bf.read_text())
        return dict(stored["hashes"] if "hashes" in stored else stored)
    opened = time.time_ns()
    combined: dict[str, str] = {}
    for inp in inputs:
        combined.update(_hash_path(inp.path, run_dir=run_dir))
    _write_baseline(bf, inputs, combined, opened=opened)
    return combined


def _write_baseline(bf: Path, inputs: list[DeclaredInput], hashes: dict[str, str], *,
                    opened: int, blamed: set[str] | None = None) -> None:
    """``opened``: when the hashing began. ``blamed``, a window's: the paths the run had
    already blamed by then."""
    record = {
        "opened": opened,
        **({"blamed": sorted(blamed)} if blamed is not None else {}),
        "inputs": [
            {"kind": inp.kind, "name": inp.name, "path": str(inp.path),
             "source_format": inp.source_format}
            for inp in inputs
        ],
        "hashes": hashes,
    }
    bf.parent.mkdir(parents=True, exist_ok=True)
    _write_whole(bf, json.dumps(record, indent=2, sort_keys=True) + "\n")


def window_baseline(run_dir: Path, at: Path, inputs: list[DeclaredInput]) -> dict[str, str]:
    """A baseline of the inputs as they are now, for one check window, kept in ``at``.

    Written afresh on every call, so a write made before the window (by a reviewer that
    ran the mode beside the check, say) is not blamed on what runs in it. A file the run
    already found damaged (``seen`` in `DAMAGE_FILE`) keeps the record it had before the
    damage, as the run's own baseline would: writing it again in this window, even with
    the same content, is caught, and caught as repeated. Damage stays the run's
    (`DAMAGE_FILE` in ``run_dir``), whichever window found it. A file restored by now is
    no longer damaged: the same damage done again in this window (deleted again, say) is
    a new write, not the old one still there.
    """
    opened = time.time_ns()
    combined: dict[str, str] = {}
    for inp in inputs:
        combined.update(_hash_path(inp.path, run_dir=run_dir))
    roots = [Path(inp.path) for inp in inputs]
    with _STATE_LOCK:  # the check's runs open their windows at once
        state = _damage_state(run_dir)
        restored = []
        for path in state["seen"]:
            if path not in combined and not any(Path(path).is_relative_to(root) for root in roots):
                continue
            original = state["original"].get(path)
            if path in state["original"] and _same(original, combined.get(path)):
                restored.append(path)
            elif original is None:
                combined.pop(path, None)  # the mode added it: it was not there to begin with
            else:
                combined[path] = original
        for path in restored:
            del state["seen"][path], state["original"][path]
        if restored:
            _write_damage_state(run_dir, state)
    _write_baseline(Path(at) / BASELINE_FILE, inputs, combined, opened=opened,
                    blamed=_paths(state["history"]))
    return combined


def _load_inputs(run_dir: Path, *, at: Path | None = None) -> list[DeclaredInput]:
    """Read the declared inputs back from the stored baseline file (``at``'s, when given)."""
    bf = Path(at if at is not None else run_dir) / BASELINE_FILE
    if not bf.is_file():
        return []
    stored = json.loads(bf.read_text())
    entries = stored.get("inputs") or []
    return [
        DeclaredInput(
            kind=e["kind"], name=e["name"], path=Path(e["path"]),
            source_format=e.get("source_format", ""),
        )
        for e in entries
    ]


def copy(
    inputs: list[DeclaredInput],
    dest: Path,
    *,
    run_dir: Path,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Copy declared inputs into *dest*, return (knob_overrides, source_overrides).

    Skips ``.factory`` and the run folder itself to prevent recursion when the
    input is ``.`` or contains the run folder. Copies ``.git``, so a repository stays
    a repository; a ``.git`` file pointing outside the input (a linked worktree) is
    not copied, since git would write through it into the person's repository, and
    the copy of such an input gets a repository of its own instead
    (``_standalone_repo``). ``.git/worktrees``, ``.git/*.lock`` and ``core.worktree``
    are left out for the same reason. Copies are made writable. Deletes the previous
    attempt's copies first.
    """
    try:
        if dest.exists():
            # A copy that failed partway may still hold read-only entries.
            _make_writable(dest)
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise InputCopyFailed(
            f"could not clear the previous protected copies at {dest}: {exc}"
        ) from exc

    knob_overrides: dict[str, str] = {}
    source_overrides: dict[str, dict[str, str]] = {}
    for inp in inputs:
        prefix = "knob" if inp.kind == "knob" else "data"
        copy_dest = dest / f"{prefix}-{inp.name}"
        try:
            if inp.path.is_dir():
                copy_folder(inp.path, copy_dest, run_dir=run_dir)
            else:
                copy_dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(inp.path, copy_dest / inp.path.name)
                copy_dest = copy_dest / inp.path.name
                _make_writable(copy_dest)
        except (shutil.Error, OSError) as exc:
            raise InputCopyFailed(
                f"could not copy your input {inp.path} for a protected run: {exc}"
            ) from exc

        if inp.kind == "knob":
            knob_overrides[inp.name] = str(copy_dest)
        else:
            override: dict[str, str] = {"source_path": str(copy_dest)}
            if inp.source_format:
                override["source_format"] = inp.source_format
            source_overrides[inp.name] = override

    return knob_overrides, source_overrides


def copy_folder(source: Path, dest: Path, *, run_dir: Path,
                leave_out: frozenset[str] = frozenset(), keep_inside_links: bool = False) -> list[str]:
    """Copy the folder *source* to *dest*, writable, reading *source* only.

    What `copy` does for one folder input: ``.factory`` and the run folder are left
    out (so a run inside its input does not copy itself), as are dangling links, links
    that would copy a folder forever or twice, and FIFOs, sockets and devices. Links
    are copied as what they point to. A ``.git`` is copied unless *leave_out* names it,
    with what would let git in the copy write into the person's repository left out
    (`copy`). Raises ``OSError`` or ``shutil.Error`` when it cannot.

    With *keep_inside_links* (a plain folder's snapshot, `target_snapshot`), a link that
    points inside *source* stays a link, rewritten relative so it points inside the
    copy; one that points outside it, into ``.factory`` or the run folder, or nowhere
    is left out. Returns those left out, by their paths in *source*: a link is never
    followed out of the folder, and a change to a link stays a change to a link.
    """
    root_resolved = Path(source).resolve()
    run_resolved = Path(run_dir).resolve()
    skipped = _COPY_SKIP_NAMES | leave_out
    left_out: list[str] = []
    kept: list[tuple[Path, Path]] = []

    def _inside(target: Path) -> bool:
        return (target.is_relative_to(root_resolved)
                and not _in_run(target, root_resolved, run_resolved)
                and not target.is_relative_to(root_resolved / ".factory"))

    def _ignore(directory: str, entries: list[str]) -> set[str]:
        ignored: set[str] = set()
        d = Path(directory).resolve()
        for entry in entries:
            full = (d / entry).resolve()
            if entry in skipped:
                ignored.add(entry)
            elif ".git" in d.parts and (
                    entry.endswith(".lock") or (entry == "worktrees" and (d / "HEAD").is_file())):
                # A git dir's `worktrees/` (the top one, or a submodule's under
                # `.git/modules`) registers the person's linked worktrees: git in the
                # copy (`worktree repair`) would rewrite their `.git` files to point
                # into the copy, which is deleted next attempt. A lock left by a git
                # command running in the original would block that ref in the copy.
                ignored.add(entry)
            elif entry == ".git" and (d / entry).is_file() and not _pointer_stays_inside(
                    d / entry, root_resolved):
                ignored.add(entry)
            elif keep_inside_links and (d / entry).is_symlink():
                relative = Path(os.path.relpath(Path(directory) / entry, source))
                if (d / entry).exists() and _inside(full):
                    kept.append((relative, full.relative_to(root_resolved)))
                else:
                    ignored.add(entry)
                    left_out.append(relative.as_posix())
            elif _in_run(full, root_resolved, run_resolved):
                ignored.add(entry)
            elif (d / entry).is_symlink() and not (d / entry).exists():
                # A dangling link has nothing to copy (the hash records its target).
                ignored.add(entry)
            elif (d / entry).is_symlink() and _redundant_link(d / entry, d, root_resolved, run_resolved):
                # Into an ancestor it would copy forever; into the same input, twice.
                ignored.add(entry)
            elif full.exists() and not full.is_dir() and not full.is_file():
                # A FIFO, socket or device has no content to copy.
                ignored.add(entry)
        return ignored

    shutil.copytree(source, dest, symlinks=keep_inside_links, dirs_exist_ok=True, ignore=_ignore)
    for relative, target in kept:
        # Pointed at by where it ends up, from the copy's own place: an absolute link, or
        # one that leaves the folder and comes back by its name, would reach the original.
        link = dest / relative
        link.unlink()
        link.symlink_to(os.path.relpath(dest / target, link.parent))
    # Writable first: the git steps below write into the copy.
    _make_writable(dest)
    if ".git" in leave_out:
        return sorted(left_out)
    if (Path(source) / ".git").is_file() and not (dest / ".git").exists():
        _standalone_repo(Path(source), dest)
    _detach_worktree_setting(dest)
    return sorted(left_out)


def _pointer_stays_inside(dot_git: Path, root: Path) -> bool:
    """Whether a ``.git`` file (``gitdir: <path>``) is relative and points inside the
    input, so its copy points inside the copy (a submodule under ``.git/modules``)."""
    try:
        text = dot_git.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith("gitdir:"):
            pointer = Path(line[len("gitdir:"):].strip())
            if pointer.is_absolute():
                return False
            return (dot_git.parent / pointer).resolve().is_relative_to(root)
    return False


def _make_writable(path: Path) -> None:
    """Give the owner write access to the copy: a read-only input (a shared fixture,
    a checkout made read-only on purpose) copies read-only, and the mode could not
    write its own copy (c1_1129_2130: ``git init`` on the copy failed)."""
    targets = [path]
    if path.is_dir() and not path.is_symlink():
        for dirpath, dirnames, filenames in os.walk(path):
            targets.extend(Path(dirpath) / name for name in (*dirnames, *filenames))
    for target in targets:
        try:
            mode = target.lstat().st_mode
            if not stat.S_ISLNK(mode) and not mode & stat.S_IWUSR:
                target.chmod(stat.S_IMODE(mode) | stat.S_IWUSR)
        except OSError:
            continue


def _detach_worktree_setting(copy_dest: Path) -> None:
    """Drop ``core.worktree`` from the copy's git config: an absolute one makes git
    in the copy act on the person's files (``git rm`` there deletes the original)."""
    config = copy_dest / ".git" / "config"
    if not config.is_file():
        return
    try:
        done = subprocess.run(
            ["git", "config", "--file", str(config), "--unset-all", "core.worktree"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise InputCopyFailed(
            f"could not clear core.worktree in the protected copy {copy_dest}: {exc}"
        ) from exc
    # 5: the setting was not there.
    if done.returncode not in (0, 5):
        raise InputCopyFailed(
            f"could not clear core.worktree in the protected copy {copy_dest}, so git "
            f"there could act on your files: {done.stderr.strip()}"
        )


def _standalone_repo(original: Path, copy_dest: Path) -> None:
    """Give the copy of a linked worktree a repository of its own at the same commit.

    The person's files (committed or not) are already in *copy_dest*; this adds a
    ``.git`` cloned from *original* with HEAD on the same branch and commit and the
    index reset to it, so ``git status``/``git diff`` show the same uncommitted
    changes as in the original (staged changes show as unstaged: their blobs may not
    be in the clone). The clone's ``origin`` (the person's checkout) is removed so
    nothing is pushed back into it. If git cannot do it (an unborn branch, a broken
    pointer), the copy has no repository of its own and the run is warned."""
    tmp = copy_dest.parent / f"{copy_dest.name}.git-clone"

    def git(*args: str, cwd: Path, timeout: int = 30) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
            timeout=timeout,
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD", cwd=original)
        branch = subprocess.run(
            ["git", "symbolic-ref", "-q", "--short", "HEAD"], cwd=original,
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        shutil.rmtree(tmp, ignore_errors=True)
        git("clone", "-q", "--no-checkout", "--no-hardlinks", str(original), str(tmp),
            cwd=copy_dest.parent, timeout=300)
        git("cat-file", "-e", f"{head}^{{commit}}", cwd=tmp)
        if branch:
            git("update-ref", f"refs/heads/{branch}", head, cwd=tmp)
            git("symbolic-ref", "HEAD", f"refs/heads/{branch}", cwd=tmp)
        else:
            git("update-ref", "--no-deref", "HEAD", head, cwd=tmp)
        git("remote", "remove", "origin", cwd=tmp)
        shutil.move(str(tmp / ".git"), str(copy_dest / ".git"))
        git("reset", "-q", cwd=copy_dest, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(copy_dest / ".git", ignore_errors=True)
        from refactory_dsh import target_guard
        target_guard.warn(
            f"your input {original} is a linked git worktree and its protected copy "
            f"could not get a repository of its own ({exc}); the copy has no .git, so "
            "git run in it finds whatever repository encloses the run folder, if any"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check(
    run_dir: Path,
    inputs: list[DeclaredInput] | None = None,
    *,
    receipt: dict[str, Any] | None = None,
    at: Path | None = None,
) -> None:
    """Compare current hashes against the stored baseline; raise on change.

    When *inputs* is ``None``, reads the declared inputs from the baseline file,
    so callers like ``gate_judges`` can call ``check(ctx.workdir)`` with nothing else.
    ``at`` compares against a window's baseline (`window_baseline`) instead of the run's.

    If the same set of changes was already detected on a previous attempt,
    ``InputChanged.repeated`` is set so the caller can stop instead of
    sending it to repair again. For a window, previous means before it opened: what an
    overlapping window of the same attempt found meanwhile has not gone back for a fix.

    A file is restored when it is again as it was before the damage, by the earliest of
    the attempt's windows (`_as_first_found`), not when it is as this window found it: a
    window opened after the write found the damage. One a run changed and undid before the
    check is a write too, but leaves the person nothing to restore (`_UNDONE`).
    """
    if inputs is None:
        inputs = _load_inputs(run_dir, at=at)
    if not inputs:
        return
    before = baseline(run_dir, inputs, at=at)
    window = json.loads((Path(at if at is not None else run_dir) / BASELINE_FILE).read_text())
    after: dict[str, str] = {}
    for inp in inputs:
        after.update(_hash_path(inp.path, run_dir=run_dir))
    with _STATE_LOCK:
        new, repeated = _judge(run_dir, inputs, before, after, window=window, at=at)
    if not new:
        return
    from refactory_dsh import target_guard
    target_guard.warn(
        f"a run of the created mode wrote into your input: {'; '.join(new[:3])}"
        f"{' (and more)' if len(new) > 3 else ''}. The build goes back for a fix"
        + ("; the run's ending lists every file to restore" if _to_restore(new) else ""))
    raise InputChanged(new, receipt=receipt, repeated=repeated)


def _judge(run_dir: Path, inputs: list[DeclaredInput], before: dict[str, str],
           after: dict[str, str], *, window: dict[str, Any],
           at: Path | None) -> tuple[list[str], bool]:
    """`check`'s verdict, kept in `DAMAGE_FILE`: the changes to blame, and whether every
    one is to a file blamed before."""
    state = _damage_state(run_dir)
    seen: dict[str, str] = state["seen"]
    new: list[str] = []
    original: dict[str, str | None] = state["original"]
    blamed_before = (set(window["blamed"]) if "blamed" in window
                     else _paths(state["history"]))
    # Damage found under another input (a window over other inputs: an adversarial case
    # points its input knob at a fixture) is not this check's to judge, nor to forget.
    roots = [Path(inp.path) for inp in inputs]
    judged = {path for path in seen
              if path in before or path in after or any(Path(path).is_relative_to(root)
                                                        for root in roots)}
    for path in sorted(before.keys() | after.keys() | judged):
        orig, cur = before.get(path), after.get(path)
        if path in seen:
            person = original.get(path, orig)
        elif _same(orig, cur):
            continue  # untouched, or re-saved unchanged
        else:
            person = _as_first_found(at, window, path, orig)
        if _same(person, cur):
            if path not in seen:
                change = f"{_UNDONE[0 if cur is None else 1]}: {path}"
                if path in blamed_before or change not in state["history"]:
                    new.append(change)
            seen.pop(path, None)  # restored, or added by the mode and since removed
            original.pop(path, None)
            continue
        now = cur if cur is not None else "removed"
        if seen.get(path) == now:
            continue  # damage already found and blamed, not written again since
        seen[path], original[path] = now, person
        kind = "added" if person is None else "removed" if cur is None else "modified"
        new.append(f"{kind}: {path}")
    if not new:
        _write_damage_state(run_dir, state)
        return [], False
    # The same file written again after the build went back for a fix: the fix did not
    # stop it. A clean check in between (smoke on copies, before QA wrote again) does
    # not make it new.
    repeated = _paths(new) <= blamed_before
    state["history"] += [change for change in new if change not in state["history"]]
    _write_damage_state(run_dir, state)
    return new, repeated


def _paths(changes: list[str]) -> set[str]:
    """The paths a list of changes names, whatever kind each change was."""
    return {change.split(": ", 1)[-1] for change in changes}


def _to_restore(changes: list[str]) -> list[str]:
    """The changes that left a file other than the person had it (not `_UNDONE`)."""
    return [change for change in changes if change.split(": ", 1)[0] not in _UNDONE]


def what_to_do(changes: list[str]) -> str:
    """What the person is told to do about ``changes`` before a rerun."""
    return ("restore it from your own copy and rerun" if _to_restore(changes) else
            "your files are as you left them, so there is nothing to restore; rerun")


def _as_first_found(at: Path | None, window: dict[str, Any], path: str,
                    orig: str | None) -> str | None:
    """``path``'s record in the earliest window of the same attempt (the folders beside
    ``at``) that covers it, or ``orig``, this window's: one that opened after a run wrote
    found that run's file, not the person's."""
    if at is None or window.get("opened") is None:
        return orig
    first, record = window["opened"], orig
    for bf in Path(at).parent.glob(f"*/{BASELINE_FILE}"):
        other = json.loads(bf.read_text())
        if other.get("opened") is not None and other["opened"] < first and any(
                Path(path).is_relative_to(inp["path"]) for inp in other["inputs"]):
            first, record = other["opened"], other["hashes"].get(path)
    return record


#: Held while a window that opens, or a check, reads and rewrites `DAMAGE_FILE`.
_STATE_LOCK = threading.Lock()


def _unreadable(run_dir: Path, why: object) -> str:
    return (f"the record of what this run changed in your input ({Path(run_dir) / DAMAGE_FILE}) "
            f"cannot be read ({why}), so refactory cannot tell which of your input files a run "
            "of the created mode changed; compare your input with your own copy, then start a "
            "new run")


def _damage_state(run_dir: Path) -> dict[str, Any]:
    """What `DAMAGE_FILE` holds, empty when there is none. One that cannot be read stops
    the run (`BuildLoopStop`): read as empty, the damage it named would be taken for the
    person's own files."""
    df = Path(run_dir) / DAMAGE_FILE
    if not df.exists():
        return {"history": [], "seen": {}, "original": {}}
    try:
        stored = json.loads(df.read_text())
        history, seen, original = (stored.get("history", []), stored.get("seen", {}),
                                   stored.get("original", {}))
        if not (isinstance(history, list) and isinstance(seen, dict)
                and isinstance(original, dict)):
            raise ValueError("not a damage record")
    except (OSError, ValueError, AttributeError) as exc:
        from refactory_dsh.run import BuildLoopStop
        raise BuildLoopStop(_unreadable(run_dir, exc)) from exc
    return {"history": [str(h) for h in history], "seen": {str(k): str(v) for k, v in seen.items()},
            "original": {str(k): (None if v is None else str(v)) for k, v in original.items()}}


def _write_damage_state(run_dir: Path, state: dict[str, Any]) -> None:
    if not state["history"] and not state["seen"] and not (Path(run_dir) / DAMAGE_FILE).exists():
        return
    if not state["original"]:
        state = {key: value for key, value in state.items() if key != "original"}
    _write_whole(Path(run_dir) / DAMAGE_FILE, json.dumps(state, indent=2, sort_keys=True) + "\n")


def _write_whole(path: Path, text: str) -> None:
    """Replace ``path`` in one rename: a run stopped meanwhile leaves the old or the new
    file, never part of one."""
    handle, pending = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(text)
        os.chmod(pending, 0o644)
        os.replace(pending, path)
    except BaseException:
        Path(pending).unlink(missing_ok=True)
        raise


def damage(run_dir: Path) -> list[str]:
    """Every change to the person's input this run found, in order (empty when none)."""
    return _damage_state(run_dir)["history"]


def still_changed(run_dir: Path) -> list[str]:
    """The input files still changed at the last check (not restored since)."""
    return sorted(_damage_state(run_dir)["seen"])


def stop_notice(run_dir: Path) -> str:
    """A short line naming the input damage, to put FIRST in a message that ends the
    run (the spine keeps only the start of a long stop message), or ''."""
    from refactory_dsh.run import BuildLoopStop
    try:
        found = _to_restore(damage(run_dir))
    except BuildLoopStop as exc:  # beside another stop's reason, never instead of it
        return f"{str(exc)[:1].upper()}{str(exc)[1:]}. "
    if not found:
        return ""
    kind, _, first = found[0].partition(": ")
    shown = f"{kind} {Path(first).name}" + (f" and {len(found) - 1} more" if len(found) > 1 else "")
    return (f"Your input was changed during this run ({shown}); restore it from your own "
            f"copy (full list: {Path(run_dir) / DAMAGE_FILE}). ")


def damage_notice(run_dir: Path) -> str:
    """The line naming every input file to restore, for the run's ending, or ''."""
    found = damage(run_dir)
    if not found:
        return ""
    def _shown(items: list[str]) -> str:
        return "; ".join(items[:10]) + (f" (and {len(items) - 10} more)" if len(items) > 10 else "")
    restore = _to_restore(found)
    undone = [change for change in found if change not in restore]
    left_alone = (f"a run of the created mode wrote into your input during this run and "
                  f"undid it: {_shown(undone)}. Your files are as they were when the check "
                  "started, so there is nothing to restore" if undone else "")
    if not restore:
        return left_alone
    notice = (f"a run of the created mode wrote into your input during this run: "
              f"{_shown(restore)}. Restore these files from your own copy")
    left = still_changed(run_dir)
    if left:
        notice += (f". Still changed at the last check, so later attempts could not show "
                   f"that the fix stopped these writes: {_shown(left)}")
    return f"{notice}. Also, {left_alone}" if left_alone else notice


def _same(old: str | None, new: str | None) -> bool:
    """Whether a file is as it was: absent both times, or the same content (`_differs`)."""
    if old is None or new is None:
        return old is new
    return not _differs(old, new)


def _differs(old: str, new: str) -> bool:
    """Whether two records differ in content. A record is ``<sha256>@<mtime_ns>``; the
    write time only tells a new write over damage already found (``check``), never a
    change from the original, so a file re-saved unchanged or restored is not damage
    (and a baseline written before write times were recorded holds the digest alone)."""
    return old.split("@", 1)[0] != new.split("@", 1)[0]


def _changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed: list[str] = []
    for path in sorted(before.keys() | after.keys()):
        if path not in before:
            changed.append(f"added: {path}")
        elif path not in after:
            changed.append(f"removed: {path}")
        elif _differs(before[path], after[path]):
            changed.append(f"modified: {path}")
    return changed


# ── the copies themselves (C33) ──────────────────────────────────────────────────────


class InputCopyChanged(ValueError):
    """A run of the created mode wrote into its own copy of the input (C33).

    The person's files were not touched, since the run was given copies, but a mode that
    writes into the input it is handed (``git init``, a commit, a chmod, an edit in place)
    would write into the person's folder in real use. A repairable code finding, typed:
    its text quotes paths the mode chose, so it is never classified by its words.
    ``failure`` is how the same run failed, when it also failed: the builder is told both,
    so it does not fix the write only to meet the failure on its next attempt.
    """

    def __init__(self, changes: list[str], failure: str = ""):
        self.changes = changes
        self.failure = failure
        summary = "; ".join(changes[:5]) + (f" (and {len(changes) - 5} more)"
                                            if len(changes) > 5 else "")
        super().__init__(
            f"the run wrote into its copy of the input (the person's own files were not "
            f"touched, but in real use they would be): {summary}. A created mode must "
            "never write into its inputs: work on a copy or a scratch repository of its "
            "own and hand back files, a patch or a branch"
            + (f". The same run also failed: {failure}" if failure else ""))


#: The parts of a ``.git`` folder whose change is a write into the repository: what HEAD
#: points at, the branches and tags, the settings. Not the index or the objects, which git
#: rewrites on a read-only command (``git status`` refreshes the index).
_GIT_STATE = ("HEAD", "config", "packed-refs", "refs")

#: What a read-only run leaves behind and nobody would call a write into the input: the
#: caches Python, pytest, mypy and ruff write beside the files they read (running a test
#: suite in the copy writes them). Left out of `snapshot_copies`.
_CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_CACHE_SUFFIXES = (".pyc",)


def snapshot_copies(root: Path) -> dict[str, str]:
    """Every file under ``root`` (a run's ``input-copies``), by its path relative to it,
    as ``<sha256>:<mode bits>``: so an edit, an added or removed file and a chmod all show.

    A ``.git`` is recorded too, unlike `_hash_path`: its presence (``<dir>/.git``, so a
    ``git init`` shows) and its state (`_GIT_STATE`, so a commit, a new branch or a
    changed setting shows). Tool caches (`_CACHE_DIRS`, ``*.pyc``) are left out.
    """
    root = Path(root)
    found: dict[str, str] = {}
    if not root.is_dir():
        return found

    def record(path: Path) -> str | None:
        digest = _record(path)
        if digest is None:
            return None
        try:
            mode = stat.S_IMODE(path.lstat().st_mode)
        except OSError:
            return None
        return f"{digest.split('@', 1)[0]}:{mode:o}"

    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if ".git" in dirnames or ".git" in filenames:
            dot_git = here / ".git"
            found[str(dot_git.relative_to(root))] = "git-dir" if dot_git.is_dir() else (
                record(dot_git) or "git-file")
            if dot_git.is_dir():
                for part in _GIT_STATE:
                    state = dot_git / part
                    paths = [state] if state.is_file() else sorted(
                        p for p in state.rglob("*") if p.is_file()) if state.is_dir() else []
                    for path in paths:
                        entry = record(path)
                        if entry is not None:
                            found[str(path.relative_to(root))] = entry
        dirnames[:] = [d for d in dirnames if d != ".git" and d not in _CACHE_DIRS]
        for name in filenames:
            if name == ".git" or name.endswith(_CACHE_SUFFIXES):
                continue
            entry = record(here / name)
            if entry is not None:
                found[str((here / name).relative_to(root))] = entry
    return found


def copy_changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """What changed between two `snapshot_copies`, each change named with its path."""
    changed: list[str] = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        git = path.endswith("/.git") or path == ".git"
        if old is None:
            changed.append(f"added: {path}" + (" (a repository was created)" if git else ""))
        elif new is None:
            changed.append(f"removed: {path}")
        elif old.split(":", 1)[0] == new.split(":", 1)[0]:
            changed.append(f"permissions changed: {path} ({old.split(':', 1)[1]} -> "
                           f"{new.split(':', 1)[1]})")
        else:
            changed.append(f"modified: {path}")
    return changed


# ── a write the shield refused ───────────────────────────────────────────────────────


class InputWriteRefused(InputCopyChanged):
    """A run of the created mode tried to write into the person's own input, and the shield
    its code runs behind refused it (`refused_writes`): nothing was written, so the input
    guard has nothing to find, but without the shield the person's files would have been
    changed. The same repairable finding as a write into a copy, typed as it is."""

    def __init__(self, changes: list[str], failure: str = ""):
        ValueError.__init__(self, (
            "the run tried to write into your input, and the sandbox refused it (your files "
            "were not touched, but without the sandbox they would be): "
            + "; ".join(changes[:5]) + (f" (and {len(changes) - 5} more)" if len(changes) > 5 else "")
            + ". A created mode must never write into its inputs: work on the copy it is "
            "given or a scratch folder of its own and hand back files, a patch or a branch"
            + (f". The same run also failed: {failure}" if failure else "")))
        self.changes = changes
        self.failure = failure


#: The errors a shield answers a write it refuses with: Seatbelt's EPERM, Landlock's
#: EACCES, and EROFS for bubblewrap's read-only view of the machine.
_REFUSING = frozenset((errno.EPERM, errno.EACCES, errno.EROFS))
#: How programs say the system refused them a file, each naming the file by an absolute
#: path (a relative one names a file of the run's folder, never the person's input):
#: Python, ``[Errno 1] Operation not permitted: '<path>'`` (in double quotes when the path
#: holds a single one, and `` -> '<path>'`` after it for a rename or a link); Node,
#: ``EPERM: operation not permitted, open '<path>'``; and the shell and its tools,
#: ``bash: <path>: Operation not permitted``, ``cp: <path>: Permission denied``.
_REFUSALS = (
    re.compile(r"""\[Errno (?P<errno>\d+)\] [^\n\[\]'"]*?: (?P<q>['"])(?P<path>/[^\n]*?)(?P=q)"""
               r"""(?: -> (?P<q2>['"])(?P<path2>/[^\n]*?)(?P=q2))?"""),
    re.compile(r"\b(?P<code>EPERM|EACCES|EROFS): [a-z -]+, [a-z]+ '(?P<path>/[^'\n]+)'"
               r"(?: -> '(?P<path2>/[^'\n]+)')?"),
    re.compile(r"(?:^|[\s:])(?P<path>/[^\n:]+): (?P<said>Operation not permitted|Permission denied"
               r"|Read-only file system)\b", re.MULTILINE),
)
_SAID = {"Operation not permitted": errno.EPERM, "Permission denied": errno.EACCES,
         "Read-only file system": errno.EROFS}


def refused_writes(text: str, inputs: list[DeclaredInput]) -> list[str]:
    """The files of the person's ``inputs`` (their originals, never the run's copies) that a
    run's error or output ``text`` says the system refused it (`_REFUSALS`), each as
    ``refused: <path>``.

    A run behind the shield (`run_confine.code_shield`) may read the person's input but
    never write it: its write fails where it is made and the input guard, which compares
    the files, finds nothing. A run that is expected to stop (an adversarial case, the
    platform's already-holds case) would have that failure read as stopping well: this is
    what tells it apart. A refusal no program said in those words is not found; the write
    was still refused."""
    roots = [Path(os.path.realpath(inp.path)) for inp in inputs]
    found: list[str] = []
    for pattern in _REFUSALS:
        for match in pattern.finditer(text or ""):
            named = match.groupdict()
            code = (int(named["errno"]) if named.get("errno")
                    else getattr(errno, named["code"]) if named.get("code") else _SAID[named["said"]])
            if code not in _REFUSING:
                continue
            for path in (named.get("path"), named.get("path2")):
                if not path:
                    continue
                real = Path(os.path.realpath(path))
                change = f"refused: {path}"
                if change not in found and any(real == root or root in real.parents for root in roots):
                    found.append(change)
    return found
